// SPDX-License-Identifier: Apache-2.0
//! The tokenizers a build compiles in.
//!
//! A binary has only the tokenizers it was built with, so a build has to know those of every
//! checkpoint its models can be. They are in two places: the Hub's cache on this machine, and the Hub,
//! for the repositories `scratchy-models`' build found there that are a selected model ([`Store`]).
//! There may be a hundred of those, and they have a few tokenizers between them: a file is
//! fetched once however many have it, and two files that mean one tokenizer are compiled once
//! ([`Meaning`]).

use rayon::prelude::*;
use scratchy_core_model::compiled_tokenizer::{self, CONFIG, TOKENIZER};
use scratchy_tokenizer_compiler::{Compiled, Digest, Fail, Meaning, Tables, compile};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::write_if_changed;

/// What answers for the repositories' files: the Hub.
pub trait Hub: Sync {
    /// What `file` of `repo` is stored as, if it has one.
    fn stored(&self, repo: &str, file: &str) -> Result<Option<Stored>, Unanswered>;
    fn read(&self, repo: &str, file: &str) -> Result<Vec<u8>, Unanswered>;
}

/// What the Hub has a file as.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Stored {
    /// The hash of it that is its name.
    hash: String,
    /// How many bytes it is.
    size: u64,
}

impl Stored {
    /// As the headers of an answer say it: the `etag`, and the size in decimal.
    pub fn from_headers(etag: &str, size: &str) -> Option<Self> {
        Some(Self {
            hash: etag.trim_matches('"').to_string(),
            size: size.parse().ok()?,
        })
    }
}

/// The Hub did not say. That a repository has no such file is an answer.
#[derive(Debug)]
pub struct Unanswered;

/// A repository, and where its `config.json` is.
pub struct Repository {
    pub id: String,
    pub config: PathBuf,
}

/// The tokenizer files of repositories: each file once, as `blobs/<its hash>`, and for each
/// repository a directory with links to its own, as a snapshot in the Hub's cache is.
pub struct Store {
    pub root: PathBuf,
    /// How long what the Hub said of a repository is taken to be so.
    pub fresh: Duration,
    /// A Hub's cache, which a file is taken from if it is there.
    pub cache: PathBuf,
}

/// In a repository's directory, a file as old as the Hub's last answer for all of its files.
const ANSWERED: &str = "answered";

impl Store {
    /// Brings the files of `repositories` up to date with `hub`. The directories of those that have
    /// been answered for, now or before, and the ids of those that `hub` did not answer for now: such
    /// a one keeps the files it had, and is asked for again by the next build.
    pub fn refresh(
        &self,
        hub: &dyn Hub,
        repositories: &[Repository],
    ) -> std::io::Result<(Vec<PathBuf>, Vec<String>)> {
        std::fs::create_dir_all(self.root.join("blobs"))?;
        let stale = repositories
            .par_iter()
            .filter(|repository| !self.is_fresh(repository));
        let answers: Vec<(&Repository, Option<Vec<_>>)> = stale
            .map(|repository| {
                let stored = |file| Some((file, hub.stored(&repository.id, file).ok()?));
                (
                    repository,
                    [TOKENIZER, CONFIG].into_iter().map(stored).collect(),
                )
            })
            .collect();
        // Each file there is, and a repository that has it.
        let files: BTreeMap<&Stored, (&str, &str)> = answers
            .iter()
            .flat_map(|(repository, files)| {
                files.iter().flatten().map(|file| (&repository.id, file))
            })
            .filter_map(|(id, (file, stored))| Some((stored.as_ref()?, (id.as_str(), *file))))
            .collect();
        files
            .par_iter()
            .filter(|(stored, _)| !self.blob(stored).is_file())
            .try_for_each(
                |(stored, (id, file))| match self.bytes(hub, stored, id, file) {
                    Some(bytes) => replace(&self.blob(stored), |to| std::fs::write(to, bytes)),
                    None => Ok(()),
                },
            )?;

        let mut unanswered = Vec::new();
        for (repository, files) in answers {
            let here = |(_, stored): &(_, Option<Stored>)| {
                (stored.as_ref()).is_none_or(|stored| self.blob(stored).is_file())
            };
            match files.filter(|files| files.iter().all(here)) {
                Some(files) => self.link(repository, &files)?,
                None => unanswered.push(repository.id.clone()),
            }
        }
        let known = (repositories.iter())
            .map(|repository| self.directory(&repository.id))
            .filter(|directory| directory.join(ANSWERED).is_file())
            .collect();
        Ok((known, unanswered))
    }

    fn blob(&self, stored: &Stored) -> PathBuf {
        self.root.join("blobs").join(&stored.hash)
    }

    fn directory(&self, id: &str) -> PathBuf {
        hf_hub_downloader::cache::repo_dir(&self.root, id)
    }

    fn is_fresh(&self, repository: &Repository) -> bool {
        let answered = std::fs::metadata(self.directory(&repository.id).join(ANSWERED));
        let age = (answered.and_then(|answered| answered.modified()).ok())
            .and_then(|answered| answered.elapsed().ok());
        age.is_some_and(|age| age < self.fresh)
    }

    /// The file that is `stored`, which `id` has as `file`: from the cache, or from the Hub. What is
    /// not of its size is not all of it.
    fn bytes(&self, hub: &dyn Hub, stored: &Stored, id: &str, file: &str) -> Option<Vec<u8>> {
        let is_it = |bytes: &Vec<u8>| bytes.len() as u64 == stored.size;
        let cached = std::fs::read_dir(&self.cache).into_iter().flatten();
        let cached = cached.flatten().find_map(|repo| {
            let blob = repo.path().join("blobs").join(&stored.hash);
            std::fs::read(blob).ok().filter(is_it)
        });
        cached.or_else(|| hub.read(id, file).ok().filter(is_it))
    }

    /// Makes `repository`'s directory hold `files`, those that it has, and no others.
    fn link(
        &self,
        repository: &Repository,
        files: &[(&str, Option<Stored>)],
    ) -> std::io::Result<()> {
        let directory = self.directory(&repository.id);
        std::fs::create_dir_all(&directory)?;
        let link = |file: &str, to: &Path| {
            replace(&directory.join(file), |link| {
                std::os::unix::fs::symlink(to, link)
            })
        };
        for (file, stored) in files {
            match stored {
                Some(stored) => link(file, &self.blob(stored))?,
                None => match std::fs::remove_file(directory.join(file)) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                    _ => {}
                },
            }
        }
        link("config.json", &repository.config)?;
        // Last: with it the directory is whole.
        std::fs::write(directory.join(ANSWERED), "")
    }
}

/// Puts what `write` writes at `path`, whole or not at all: another build may be reading it, or
/// writing the same.
fn replace(path: &Path, write: impl FnOnce(&Path) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".{}", std::process::id()));
    write(Path::new(&temporary))?;
    std::fs::rename(&temporary, path)
}

/// A checkpoint's directory, and the repository it is of.
struct Checkpoint {
    repo: String,
    directory: PathBuf,
}

/// The checkpoints in the Hub's cache at `root`.
fn cached(root: &Path) -> Vec<Checkpoint> {
    let read = |path: &Path| std::fs::read_dir(path).into_iter().flatten().flatten();
    read(root)
        .filter_map(|repo| Some((repo_id(&repo.path())?, repo.path())))
        .flat_map(|(repo, path)| {
            read(&path.join("snapshots")).map(move |snapshot| Checkpoint {
                repo: repo.clone(),
                directory: snapshot.path(),
            })
        })
        .collect()
}

/// The repository a directory of the Hub's cache, or of a [`Store`], is named for.
fn repo_id(directory: &Path) -> Option<String> {
    let name = directory.file_name()?.to_str()?;
    Some(name.strip_prefix("models--")?.replace("--", "/"))
}

/// A checkpoint config's identity for matching: its hidden size, layers and vocabulary size, the text
/// decoder's when `text_config` nests it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Shape {
    hidden_size: u64,
    layers: u64,
    vocab_size: u64,
}

impl Shape {
    pub(crate) fn of(config: &Path) -> Option<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(config).ok()?).ok()?;
        let text = config
            .get("text_config")
            .filter(|text| text.is_object())
            .unwrap_or(&config);
        let field = |name: &str| {
            text.get(name)
                .or_else(|| config.get(name))
                .and_then(serde_json::Value::as_u64)
        };
        Some(Self {
            hidden_size: field("hidden_size")?,
            layers: field("num_hidden_layers")?,
            vocab_size: field("vocab_size")?,
        })
    }
}

/// One `tokenizer.json`, for the checkpoints that name the same special tokens beside it.
struct File {
    text: Vec<u8>,
    registered: Vec<String>,
    blobs: BTreeSet<String>,
    repos: BTreeSet<String>,
    shapes: BTreeSet<Shape>,
}

/// One tokenizer: the files that mean it, by the digest of their bytes and what is registered beside
/// them, each with the blobs it is; and the repositories that have one of them.
struct Tokenizer {
    meaning: Meaning,
    files: BTreeMap<(Digest, Vec<String>), BTreeSet<String>>,
    repos: BTreeSet<String>,
    shapes: BTreeSet<Shape>,
}

/// Write `$OUT_DIR/compiled_tokenizers.rs`: the tokenizers of the checkpoints that are a model of
/// `wanted`, by its shape, each registered as a
/// `scratchy_core_model::compiled_tokenizer::CompiledTokenizer`. The checkpoints are those in the Hub's
/// cache at `cache` and those in `fetched`, directories of a [`Store`]. What to warn of is returned:
/// a tokenizer there is no stage for, and a model left without one.
pub(crate) fn compile_all(
    out_dir: &Path,
    wanted: BTreeMap<Shape, String>,
    cache: &Path,
    fetched: &[PathBuf],
) -> Vec<String> {
    let fetched = fetched.iter().filter_map(|directory| {
        Some(Checkpoint {
            repo: repo_id(directory)?,
            directory: directory.clone(),
        })
    });
    let checkpoints: Vec<Checkpoint> = cached(cache).into_iter().chain(fetched).collect();
    let mut tokenizers = tokenizers(checkpoints, &wanted);

    let compiled: Vec<Result<Compiled, Fail>> = tokenizers
        .par_iter()
        .map(|(_, tokenizer)| compile(&tokenizer.meaning))
        .collect();
    let mut warnings = Vec::new();
    let mut without = wanted;
    let mut tables = Tables::default();
    let (mut modules, mut entries) = (String::new(), String::new());
    for ((digest, tokenizer), compiled) in std::mem::take(&mut tokenizers).into_iter().zip(compiled)
    {
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(why) => {
                let repos: Vec<&str> = tokenizer.repos.iter().map(String::as_str).collect();
                warnings.push(format!(
                    "this binary will not run {}, whose tokenizer cannot be compiled: {why}",
                    repos.join(", ")
                ));
                continue;
            }
        };
        without.retain(|shape, _| !tokenizer.shapes.contains(shape));
        let module = format!("t{digest}");
        modules += &format!(
            "mod {module} {{\n    use super::*;\n    {}\n    pub(super) static TOKENIZER: Tokenizer = new();\n}}\n",
            compiled.items
        );
        entries += &entry(&digest, &module, &tokenizer);
        tables.extend(compiled.tables);
    }
    let directory = out_dir.join("tokenizer_tables");
    write_tables(&directory, &tables);
    let statics = tables.statics(|name| {
        let table = directory.join(name).display().to_string();
        format!("include_bytes!({table:?})")
    });
    let code = match modules.is_empty() {
        true => String::new(),
        false => format!("mod compiled_tokenizers {{\n{statics}{modules}{entries}}}\n"),
    };
    write_if_changed(&out_dir.join("compiled_tokenizers.rs"), &code);
    if !without.is_empty() {
        let models: Vec<String> = without.into_values().collect();
        warnings.push(format!(
            "this binary will not run a checkpoint of {}: no tokenizer of one was found, in the \
             Hugging Face cache or on the Hub: pull one and build again",
            models.join(", ")
        ));
    }
    warnings
}

/// The tokenizers of those of `checkpoints` that are a model of `wanted`, by their digests.
fn tokenizers(
    checkpoints: Vec<Checkpoint>,
    wanted: &BTreeMap<Shape, String>,
) -> Vec<(Digest, Tokenizer)> {
    // By the file itself and not the link to it: most checkpoints share one with others.
    let mut files: BTreeMap<(PathBuf, Vec<String>), File> = BTreeMap::new();
    for Checkpoint { repo, directory } in checkpoints {
        let shape = Shape::of(&directory.join("config.json"));
        let Some(shape) = shape.filter(|shape| wanted.contains_key(shape)) else {
            continue;
        };
        let Ok(path) = directory.join(TOKENIZER).canonicalize() else {
            continue;
        };
        let registered = compiled_tokenizer::registered(&directory);
        let file = files.entry((path.clone(), registered.clone()));
        let file = file.or_insert_with(|| File {
            text: std::fs::read(&path).expect("read a checkpoint's tokenizer.json"),
            registered,
            blobs: BTreeSet::new(),
            repos: BTreeSet::new(),
            shapes: BTreeSet::new(),
        });
        file.blobs
            .extend(compiled_tokenizer::blob(&directory.join(TOKENIZER)));
        file.repos.insert(repo);
        file.shapes.insert(shape);
    }
    let read: Vec<(Digest, Tokenizer)> = files
        .into_par_iter()
        .filter_map(|(_, file)| {
            let meaning = Meaning::read(&file.text, &file.registered).ok()?;
            let bytes = Digest::of(&file.text);
            let files = BTreeMap::from([((bytes, file.registered), file.blobs)]);
            let (repos, shapes) = (file.repos, file.shapes);
            let digest = meaning.digest();
            let tokenizer = Tokenizer {
                meaning,
                files,
                repos,
                shapes,
            };
            Some((digest, tokenizer))
        })
        .collect();
    let mut tokenizers: BTreeMap<Digest, Tokenizer> = BTreeMap::new();
    for (digest, one) in read {
        match tokenizers.get_mut(&digest) {
            Some(same) => {
                for (file, blobs) in one.files {
                    same.files.entry(file).or_default().extend(blobs);
                }
                same.repos.extend(one.repos);
                same.shapes.extend(one.shapes);
            }
            None => {
                tokenizers.insert(digest, one);
            }
        }
    }
    tokenizers.into_iter().collect()
}

/// The `CompiledTokenizer` that is the one in `module`.
fn entry(digest: &Digest, module: &str, tokenizer: &Tokenizer) -> String {
    const HOME: &str = "::scratchy_core_model::compiled_tokenizer";
    let files: String = (tokenizer.files.iter())
        .map(|((bytes, registered), blobs)| {
            let blobs: Vec<&String> = blobs.iter().collect();
            format!(
                "{HOME}::File {{ blobs: &{blobs:?}, bytes: {HOME}::Digest::constant::<0x{bytes}>(), registered: &{registered:?} }}, "
            )
        })
        .collect();
    let repos: Vec<&String> = tokenizer.repos.iter().collect();
    format!(
        "::scratchy_forward_compiler::inventory::submit! {{\n    \
         {HOME}::CompiledTokenizer {{\n        \
         meaning: {HOME}::Digest::constant::<0x{digest}>(),\n        \
         files: &[{files}],\n        \
         repos: &{repos:?},\n        \
         tokenizer: &{module}::TOKENIZER,\n    \
         }}\n}}\n"
    )
}

/// Writes `tables` to `directory`, a file each, and removes what is there of an earlier build.
/// A table is named by what is in it, so one that is there is as it should be.
fn write_tables(directory: &Path, tables: &Tables) {
    let write = || -> std::io::Result<()> {
        std::fs::create_dir_all(directory)?;
        for old in std::fs::read_dir(directory)?.flatten() {
            if !(old.file_name().to_str()).is_some_and(|name| tables.get(name).is_some()) {
                std::fs::remove_file(old.path())?;
            }
        }
        for name in tables.names() {
            let (path, table) = (directory.join(name), tables.get(name).unwrap_or_default());
            if !path.is_file() {
                replace(&path, |to| std::fs::write(to, table))?;
            }
        }
        Ok(())
    };
    write().unwrap_or_else(|e| panic!("write {}: {e}", directory.display()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::sync::Mutex;

    /// A Hub of these files, by repository and name, that answers for none of `down` and sends half
    /// of those of `cut`.
    #[derive(Default)]
    struct Fake {
        files: BTreeMap<(&'static str, &'static str), Vec<u8>>,
        down: BTreeSet<(&'static str, &'static str)>,
        cut: BTreeSet<(&'static str, &'static str)>,
        asked: Mutex<usize>,
        read: Mutex<Vec<String>>,
    }

    impl Fake {
        fn has(&mut self, repo: &'static str, file: &'static str, bytes: &[u8]) {
            self.files.insert((repo, file), bytes.to_vec());
        }

        fn at(&self, repo: &str, file: &str) -> Result<Option<&Vec<u8>>, Unanswered> {
            let is = |(a, b): &&(&str, &str)| *a == repo && *b == file;
            if self.down.iter().any(|down| is(&down)) {
                return Err(Unanswered);
            }
            let found = self.files.iter().find(|(name, _)| is(name));
            Ok(found.map(|(_, bytes)| bytes))
        }

        fn read(&self) -> Vec<String> {
            let mut read = self.read.lock().unwrap().clone();
            read.sort();
            read
        }
    }

    /// What the Hub has a file of `bytes` as.
    fn stored(bytes: &[u8]) -> Stored {
        Stored {
            hash: format!("{:0>64}", Digest::of(bytes).to_string()),
            size: bytes.len() as u64,
        }
    }

    impl Hub for Fake {
        fn stored(&self, repo: &str, file: &str) -> Result<Option<Stored>, Unanswered> {
            *self.asked.lock().unwrap() += 1;
            Ok(self.at(repo, file)?.map(|bytes| stored(bytes)))
        }

        fn read(&self, repo: &str, file: &str) -> Result<Vec<u8>, Unanswered> {
            self.read.lock().unwrap().push(format!("{file} of {repo}"));
            let mut bytes = self.at(repo, file)?.cloned().ok_or(Unanswered)?;
            if self.cut.iter().any(|cut| *cut == (repo, file)) {
                bytes.truncate(bytes.len() / 2);
            }
            Ok(bytes)
        }
    }

    /// A store in a directory of its own, a cache with nothing in it, and the config every
    /// repository has.
    struct Room {
        directory: tempfile::TempDir,
        store: Store,
    }

    impl Room {
        fn new() -> Self {
            let directory = tempfile::tempdir().unwrap();
            std::fs::write(directory.path().join("config.json"), config(8)).unwrap();
            let store = Store {
                root: directory.path().join("store"),
                fresh: Duration::from_secs(60),
                cache: directory.path().join("cache"),
            };
            Room { directory, store }
        }

        fn refresh(&self, hub: &Fake, repos: &[&str]) -> (Vec<PathBuf>, Vec<String>) {
            let repositories: Vec<Repository> = (repos.iter())
                .map(|id| Repository {
                    id: id.to_string(),
                    config: self.directory.path().join("config.json"),
                })
                .collect();
            self.store.refresh(hub, &repositories).unwrap()
        }

        fn read(&self, repo: &str, file: &str) -> Option<Vec<u8>> {
            std::fs::read(self.store.directory(repo).join(file)).ok()
        }

        /// Compiles the tokenizers of `directories` for a model of `config(8)`: the Rust, and what
        /// was warned of.
        fn compile(&self, directories: &[PathBuf]) -> (String, Vec<String>) {
            let out = self.directory.path().join("out");
            std::fs::create_dir_all(&out).unwrap();
            let shape = Shape::of(&self.directory.path().join("config.json")).unwrap();
            let wanted = BTreeMap::from([(shape, "tiny".to_string())]);
            let warnings = compile_all(&out, wanted, &self.store.cache, directories);
            let code = std::fs::read_to_string(out.join("compiled_tokenizers.rs")).unwrap();
            (code, warnings)
        }
    }

    fn config(hidden: u32) -> String {
        json!({"hidden_size": hidden, "num_hidden_layers": 2, "vocab_size": 1259}).to_string()
    }

    fn bytes_json() -> Value {
        serde_json::from_str(include_str!("../../../tokenizer/tests/data/bytes.json")).unwrap()
    }

    #[test]
    fn a_file_many_repositories_have_is_read_once() {
        let mut hub = Fake::default();
        for repo in ["a/one", "b/two", "c/three"] {
            hub.has(repo, TOKENIZER, b"same");
            hub.has(repo, CONFIG, repo.as_bytes());
        }
        let room = Room::new();
        let (known, unanswered) = room.refresh(&hub, &["a/one", "b/two", "c/three"]);
        assert_eq!((known.len(), unanswered.len()), (3, 0));
        let read = hub.read();
        assert_eq!(read.iter().filter(|r| r.starts_with(TOKENIZER)).count(), 1);
        assert_eq!(read.len(), 4, "{read:?}");
        for repo in ["a/one", "b/two", "c/three"] {
            assert_eq!(room.read(repo, TOKENIZER).unwrap(), b"same");
            assert_eq!(room.read(repo, CONFIG).unwrap(), repo.as_bytes());
        }
    }

    /// An answer is kept, and one that was not given is not taken to be "there is none".
    #[test]
    fn only_an_answer_is_kept() {
        let mut hub = Fake::default();
        hub.has("a/one", TOKENIZER, b"one");
        hub.has("a/one", CONFIG, b"{}");
        hub.down.insert(("a/one", CONFIG));
        let room = Room::new();
        assert_eq!(
            room.refresh(&hub, &["a/one"]),
            (vec![], vec!["a/one".to_string()])
        );
        assert_eq!(room.read("a/one", TOKENIZER), None);

        hub.down.clear();
        let (known, unanswered) = room.refresh(&hub, &["a/one"]);
        assert_eq!((known.len(), unanswered.len()), (1, 0));
        assert_eq!(room.read("a/one", CONFIG).unwrap(), b"{}");

        // Neither is asked for again while the answer is fresh.
        let asked = *hub.asked.lock().unwrap();
        room.refresh(&hub, &["a/one"]);
        assert_eq!(*hub.asked.lock().unwrap(), asked);
    }

    #[test]
    fn a_stale_answer_is_asked_for_again_and_kept_if_there_is_none() {
        let mut hub = Fake::default();
        hub.has("a/one", TOKENIZER, b"old");
        hub.has("a/one", CONFIG, b"{}");
        let mut room = Room::new();
        room.store.fresh = Duration::ZERO;
        room.refresh(&hub, &["a/one"]);

        hub.has("a/one", TOKENIZER, b"new");
        hub.down.insert(("a/one", CONFIG));
        let (known, unanswered) = room.refresh(&hub, &["a/one"]);
        assert_eq!((known.len(), unanswered.len()), (1, 1));
        assert_eq!(room.read("a/one", TOKENIZER).unwrap(), b"old");

        // Now there is no such file, which is an answer.
        hub.down.clear();
        hub.files.remove(&("a/one", CONFIG));
        let (known, unanswered) = room.refresh(&hub, &["a/one"]);
        assert_eq!((known.len(), unanswered.len()), (1, 0));
        assert_eq!(room.read("a/one", TOKENIZER).unwrap(), b"new");
        assert_eq!(room.read("a/one", CONFIG), None);
    }

    #[test]
    fn a_file_in_the_hubs_cache_is_not_read_from_the_hub() {
        let mut hub = Fake::default();
        hub.has("a/one", TOKENIZER, b"cached");
        hub.has("a/one", CONFIG, b"{}");
        let room = Room::new();
        let blobs = room.store.cache.join("models--z--other/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join(stored(b"cached").hash), b"cached").unwrap();
        room.refresh(&hub, &["a/one"]);
        assert_eq!(hub.read(), [format!("{CONFIG} of a/one")]);
        assert_eq!(room.read("a/one", TOKENIZER).unwrap(), b"cached");
    }

    #[test]
    fn bytes_that_are_not_the_files_are_not_kept() {
        let mut hub = Fake::default();
        hub.has("a/one", TOKENIZER, b"whole");
        hub.has("a/one", CONFIG, b"{}");
        let room = Room::new();
        let blobs = room.store.cache.join("models--a--one/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join(stored(b"whole").hash), b"cut sh").unwrap();
        hub.cut.insert(("a/one", TOKENIZER));
        let (known, unanswered) = room.refresh(&hub, &["a/one"]);
        assert_eq!((known.len(), unanswered.len()), (0, 1));

        hub.cut.clear();
        let (known, unanswered) = room.refresh(&hub, &["a/one"]);
        assert_eq!((known.len(), unanswered.len()), (1, 0));
        assert_eq!(room.read("a/one", TOKENIZER).unwrap(), b"whole");
    }

    /// Four repositories, of which two have the same tokenizer in files of other bytes, one has it
    /// with a special token more, and one has a tokenizer that cannot be compiled.
    #[test]
    fn each_tokenizer_is_compiled_once_and_one_that_cannot_be_is_warned_of() {
        let same = bytes_json();
        let mut resaved = same.clone();
        resaved["truncation"] = json!({"max_length": 9, "strategy": "LongestFirst", "stride": 0,
                                       "direction": "Right"});
        let mut unknown = same.clone();
        unknown["pre_tokenizer"] = json!({"type": "Quantum"});
        let mut hub = Fake::default();
        let tokenizers = [
            ("a/one", &same),
            ("b/resaved", &resaved),
            ("c/more", &same),
            ("d/unknown", &unknown),
        ];
        for (repo, tokenizer) in tokenizers {
            hub.has(repo, TOKENIZER, tokenizer.to_string().as_bytes());
        }
        let more = json!({"additional_special_tokens": ["<|more|>"]});
        hub.has("c/more", CONFIG, more.to_string().as_bytes());

        let room = Room::new();
        let (known, _) = room.refresh(&hub, &["a/one", "b/resaved", "c/more", "d/unknown"]);
        let (code, warnings) = room.compile(&known);
        assert_eq!(code.matches("CompiledTokenizer {").count(), 2, "{code}");
        assert!(code.contains(r#"repos: &["a/one", "b/resaved"]"#));
        assert!(code.contains(r#"repos: &["c/more"]"#));
        assert!(code.contains(r#"registered: &["<|more|>"]"#));
        // Their vocabulary and their merges are the same tables.
        let of = |tokenizer: &Value| {
            let meaning = Meaning::read(tokenizer.to_string().as_bytes(), &[]).unwrap();
            compile(&meaning).unwrap().tables.names().count()
        };
        let written = std::fs::read_dir(room.directory.path().join("out/tokenizer_tables"));
        let written = written.unwrap().count();
        assert!(written < 2 * of(&same), "{written} tables");

        let [warning] = &warnings[..] else {
            panic!("{warnings:?}");
        };
        assert!(warning.contains("d/unknown") && warning.contains("Quantum"));

        // Again, with the one that has more gone: its tables go too.
        let (code, _) = room.compile(&known[..2]);
        assert_eq!(code.matches("CompiledTokenizer {").count(), 1);
        let left = std::fs::read_dir(room.directory.path().join("out/tokenizer_tables"));
        assert_eq!(left.unwrap().count(), of(&same));
    }

    #[test]
    fn a_model_with_no_tokenizer_is_warned_of() {
        let room = Room::new();
        // A checkpoint in the cache, but of a model this build does not have.
        let snapshot = room.store.cache.join("models--a--other/snapshots/main");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), config(16)).unwrap();
        std::fs::write(snapshot.join(TOKENIZER), bytes_json().to_string()).unwrap();
        let (code, warnings) = room.compile(&[]);
        assert_eq!(code, "");
        assert!(
            warnings.len() == 1 && warnings[0].contains("tiny"),
            "{warnings:?}"
        );

        // And of the one it has.
        std::fs::write(snapshot.join("config.json"), config(8)).unwrap();
        let (code, warnings) = room.compile(&[]);
        assert!(code.contains(r#"repos: &["a/other"]"#));
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}
