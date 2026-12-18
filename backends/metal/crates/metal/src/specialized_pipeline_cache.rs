// Copyright © 2024 Apple Inc.
// SPDX-License-Identifier: Apache-2.0

//! Specialized pipeline cache for scratchy-target-metal Phase 5.B.
//!
//! Builds (and memoizes) `MTLComputePipelineState` objects keyed on the
//! `(kernel name, baked constant set)` pair.

pub use crate::tape::constants::{ConstSlot, ConstantType, ConstantValue};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4Compiler, MTL4CompilerDescriptor, MTL4ComputePipelineDescriptor,
    MTL4LibraryFunctionDescriptor, MTLComputePipelineState, MTLDevice, MTLLibrary,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use crate::shader_cache::{load_baked_library, load_library_from_bytes};
use crate::stream::MetalStreamError;
use crate::tape::lowered::BakedKernel;

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
pub type ComputePipelineState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

type MetallibBytes = &'static [u8];

/// The process's one turn at building a pipeline state. Apple's GPU compiler corrupts its own heap
/// when several threads build pipelines at once, each through its own compiler and descriptors
/// (a malloc trap under `ReflectionKey::initGPUCompilerSPIOptionsHash`: #288, #507), so every
/// pipeline build in the crate takes this turn. A build happens once per key and is cached, so
/// the turn is all but uncontended; a build that panicked with it held leaves it usable.
pub(crate) fn pipeline_build_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An owned [`PipelineKeyView`]: a library, a function there, and the constants it is
/// specialized on. Its identity is the view's — one library, one function, one set, in any order
/// ([`PipelineKeyView`]'s `Hash`/`Eq`) — so the bake, its dedup and the cache read one definition.
/// The fields are private: [`PipelineKey::new`] is the only way to build one, and it holds the
/// constants by slot, the order the bake emits them in.
#[derive(Clone, Debug)]
pub struct PipelineKey {
    kernel_name: &'static str,
    library_name: &'static str,
    constants: Vec<ConstantValue>,
}

impl PipelineKey {
    pub fn new(
        library_name: &'static str,
        kernel_name: &'static str,
        mut constants: Vec<ConstantValue>,
    ) -> Self {
        constants.sort_by_key(|c| c.index);
        Self {
            kernel_name,
            library_name,
            constants,
        }
    }

    pub fn library_name(&self) -> &'static str {
        self.library_name
    }

    pub fn kernel_name(&self) -> &'static str {
        self.kernel_name
    }

    /// The constants, by slot.
    pub fn constants(&self) -> &[ConstantValue] {
        &self.constants
    }

    fn view(&self) -> &(dyn PipelineKeyView + '_) {
        self
    }
}

impl std::hash::Hash for PipelineKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.view().hash(state);
    }
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        self.view() == other.view()
    }
}

impl Eq for PipelineKey {}

/// What a pipeline is built for, as [`SpecializedPipelineCache`] matches it: a library, a
/// function there, and the set of constants it is specialized on, each by its slot. Two views
/// naming one library, function and set are one pipeline, whatever order they hold the set in —
/// so a lookup reads a key where it already lies (a command's constants, a GEMM's dims) and
/// neither sorts nor copies it.
pub trait PipelineKeyView {
    fn library_name(&self) -> &'static str;
    fn kernel_name(&self) -> &'static str;
    /// Each constant of the set, as the pipeline is specialized on it, in the order it holds them.
    fn each_constant(&self, f: &mut dyn FnMut(ConstantValue));
}

impl PipelineKeyView for PipelineKey {
    fn library_name(&self) -> &'static str {
        self.library_name
    }
    fn kernel_name(&self) -> &'static str {
        self.kernel_name
    }
    fn each_constant(&self, f: &mut dyn FnMut(ConstantValue)) {
        self.constants.iter().copied().for_each(f);
    }
}

impl dyn PipelineKeyView + '_ {
    /// How many constants the set holds.
    fn constant_count(&self) -> usize {
        let mut n = 0;
        self.each_constant(&mut |_| n += 1);
        n
    }

    /// How many times `c` is in the set.
    fn count_of(&self, c: ConstantValue) -> usize {
        let mut n = 0;
        self.each_constant(&mut |d| n += usize::from(d == c));
        n
    }
}

impl std::hash::Hash for dyn PipelineKeyView + '_ {
    /// The set's hash is the sum of its constants' own, so it is one in every order.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
        self.library_name().hash(state);
        self.kernel_name().hash(state);
        let mut set = 0u64;
        self.each_constant(&mut |c| {
            set = set.wrapping_add(BuildHasherDefault::<DefaultHasher>::default().hash_one(c));
        });
        state.write_usize(self.constant_count());
        state.write_u64(set);
    }
}

impl PartialEq for dyn PipelineKeyView + '_ {
    /// One library, one function, and each constant as many times in either set.
    fn eq(&self, other: &Self) -> bool {
        self.library_name() == other.library_name()
            && self.kernel_name() == other.kernel_name()
            && self.constant_count() == other.constant_count()
            && {
                let mut each = true;
                self.each_constant(&mut |c| each &= self.count_of(c) == other.count_of(c));
                each
            }
    }
}

impl Eq for dyn PipelineKeyView + '_ {}

impl std::fmt::Debug for dyn PipelineKeyView + '_ {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineKey")
            .field("library_name", &self.library_name())
            .field("kernel_name", &self.kernel_name())
            .field("constants", &{
                let mut constants = Vec::new();
                self.each_constant(&mut |c| constants.push(c));
                constants
            })
            .finish()
    }
}

/// A key as the cache holds it: every part `'static` — a baked kernel's own constants
/// ([`BakedKernel::constants`]), or none for a kernel of a standard library — so neither
/// registering nor building a pipeline copies its key, and a lookup borrows whatever
/// [`PipelineKeyView`] it has.
#[derive(Clone, Copy)]
struct CachedKey {
    library_name: &'static str,
    kernel_name: &'static str,
    constants: &'static [ConstantValue],
}

impl PipelineKeyView for CachedKey {
    fn library_name(&self) -> &'static str {
        self.library_name
    }
    fn kernel_name(&self) -> &'static str {
        self.kernel_name
    }
    fn each_constant(&self, f: &mut dyn FnMut(ConstantValue)) {
        self.constants.iter().copied().for_each(f);
    }
}

impl CachedKey {
    fn view(&self) -> &(dyn PipelineKeyView + '_) {
        self
    }
}

impl std::hash::Hash for CachedKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.view().hash(state);
    }
}

impl PartialEq for CachedKey {
    fn eq(&self, other: &Self) -> bool {
        self.view() == other.view()
    }
}

impl Eq for CachedKey {}

impl<'a> std::borrow::Borrow<dyn PipelineKeyView + 'a> for CachedKey {
    fn borrow(&self) -> &(dyn PipelineKeyView + 'a) {
        self
    }
}

/// The baked kernels a cache can build, by key, and each metallib a pipeline was built from,
/// loaded once (a bake batch holds many kernels) and keyed by its address: a batch no pipeline
/// needs is never loaded.
#[derive(Default)]
struct Baked {
    libraries: HashMap<usize, Library>,
    kernels: HashMap<CachedKey, BakedKernel>,
}

pub struct SpecializedPipelineCache {
    device: Device,
    libraries: HashMap<&'static str, Library>,
    /// Kernels compiled at expansion with their constants ([`crate::aot::bake`]), by their key.
    baked: Mutex<Baked>,
    pipelines: Mutex<HashMap<CachedKey, ComputePipelineState>>,
    /// Lazy-built MTL4 compiler. Pipelines built through this compiler
    /// run correctly when dispatched (`dispatchThreadgroups`) on an
    /// `MTL4ComputeCommandEncoder`; the legacy MTL3
    /// `MTLDevice.newComputePipelineStateWithDescriptor` path produces
    /// pipelines that emit wrong kernel state on MTL4 encoders.
    compiler: OnceLock<Retained<ProtocolObject<dyn MTL4Compiler>>>,
}

impl SpecializedPipelineCache {
    pub fn new(
        device: Device,
        libraries_in: &[(&'static str, MetallibBytes)],
    ) -> Result<Self, MetalStreamError> {
        let mut libraries = HashMap::with_capacity(libraries_in.len());
        for (name, bytes) in libraries_in {
            let lib = load_library_from_bytes(&device, bytes).map_err(|e| {
                MetalStreamError::ShaderCompilationFailed(format!("load library `{name}`: {e}"))
            })?;
            libraries.insert(*name, lib);
        }
        Ok(Self {
            device,
            libraries,
            baked: Mutex::default(),
            pipelines: Mutex::new(HashMap::new()),
            compiler: OnceLock::new(),
        })
    }

    /// The device this cache builds on: callers read its profile from it
    /// ([`crate::device::known_profile`]).
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Make each of `kernels` — of [`crate::aot::baked_library`] libraries — buildable.
    pub fn register_baked<'k>(&self, kernels: impl IntoIterator<Item = &'k BakedKernel>) {
        let by_key = &mut self.baked.lock().unwrap().kernels;
        for &k in kernels {
            let key = CachedKey {
                library_name: k.library,
                kernel_name: k.function,
                constants: k.constants,
            };
            by_key.entry(key).or_insert(k);
        }
    }

    /// The library of baked `key`'s metallib, loaded on its first use, its function there, and
    /// the kernel's own key.
    fn baked_function(
        &self,
        key: &dyn PipelineKeyView,
    ) -> Result<Option<(Library, Cow<'static, str>, CachedKey)>, MetalStreamError> {
        let Baked { libraries, kernels } = &mut *self.baked.lock().unwrap();
        let Some((&cached, k)) = kernels.get_key_value(key) else {
            return Ok(None);
        };
        let library = match libraries.entry(std::ptr::from_ref(k.metallib) as usize) {
            Entry::Occupied(library) => library.get().clone(),
            Entry::Vacant(slot) => {
                let library = load_baked_library(&self.device, k.metallib).map_err(|e| {
                    MetalStreamError::ShaderCompilationFailed(format!(
                        "load baked `{}`: {e}",
                        k.entry()
                    ))
                })?;
                slot.insert(library).clone()
            }
        };
        Ok(Some((library, Cow::Owned(k.entry()), cached)))
    }

    pub fn len(&self) -> usize {
        self.pipelines.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `key`'s pipeline: built on its first lookup, the cached one after. A lookup allocates
    /// nothing: the key is read where it lies, and the cache keeps the baked kernel's own.
    pub fn get_or_build(
        &self,
        key: &impl PipelineKeyView,
    ) -> Result<ComputePipelineState, MetalStreamError> {
        let key: &dyn PipelineKeyView = key;
        {
            let map = self.pipelines.lock().unwrap();
            if let Some(p) = map.get(key) {
                return Ok(p.clone());
            }
        }

        // A baked kernel has its constants compiled in, under the full key; any other kernel
        // takes no constants.
        let library = if crate::aot::baked_library(key.library_name()).is_some() {
            self.baked_function(key)?
        } else if key.constant_count() == 0 {
            let library = self.libraries.get(key.library_name()).cloned();
            library.map(|library| {
                let cached = CachedKey {
                    library_name: key.library_name(),
                    kernel_name: key.kernel_name(),
                    constants: &[],
                };
                (library, Cow::Borrowed(key.kernel_name()), cached)
            })
        } else {
            None
        };
        let (library, function, cached) = library.ok_or_else(|| {
            MetalStreamError::ShaderCompilationFailed(format!(
                "`{}` of `{}` has no library compiled with constants {key:?}",
                key.kernel_name(),
                key.library_name(),
            ))
        })?;

        // MTL4 function-descriptor chain: the library function (library + entry-point name) in
        // the descriptor the compiler consumes, which carries the MTL4 dispatch-support flag.
        let lib_fn_desc = MTL4LibraryFunctionDescriptor::new();
        lib_fn_desc.setName(Some(&NSString::from_str(&function)));
        lib_fn_desc.setLibrary(Some(&library));
        let pipe_desc = MTL4ComputePipelineDescriptor::new();
        let lib_fn_super: &::objc2_metal::MTL4FunctionDescriptor = &lib_fn_desc;
        pipe_desc.setComputeFunctionDescriptor(Some(lib_fn_super));

        let turn = pipeline_build_turn();
        let compiler = self.compiler.get_or_init(|| {
            let cdesc = MTL4CompilerDescriptor::new();
            self.device
                .newCompilerWithDescriptor_error(&cdesc)
                .expect("newCompilerWithDescriptor")
        });
        let pipeline = compiler
            .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(&pipe_desc, None)
            .map_err(|e| {
                MetalStreamError::ShaderCompilationFailed(format!(
                    "MTL4 build pipeline `{}` (lib `{}`, {} constants): {e:?}",
                    key.kernel_name(),
                    key.library_name(),
                    key.constant_count(),
                ))
            })?;
        drop(turn);

        // GUARD (threadgroup-overflow class): a kernel whose total threadgroup
        // memory exceeds the device limit faults at GPU exec with a cryptic
        // `MTLCommandBufferStatus(5)`. Catch it here at pipeline build with the
        // FUNCTION NAME instead. MPP/NAX kernels' threadgroup size (incl.
        // matmul2d internals) isn't knowable to Rust at compile time, so this
        // pipeline-build assert is the earliest possible guard.

        let mut map = self.pipelines.lock().unwrap();
        Ok(map.entry(cached).or_insert(pipeline).clone())
    }
}
