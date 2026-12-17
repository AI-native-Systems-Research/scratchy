//! The tree's one rustls `CryptoProvider`: ring for everything
//! battle-tested, plus the RFC 10024 `X25519MLKEM768` hybrid key exchange,
//! stated once here.
//!
//! # Why this crate exists
//!
//! rustls 0.23.48 deprecated `crypto::ring::default_provider` because ring
//! has no post-quantum algorithms, and the only provider upstream ships PQ
//! on is aws-lc-rs — whose `aws-lc-sys` is a bindgen'd BoringSSL fork
//! needing cmake and a C/asm toolchain in every build environment,
//! including the spyre pods. This tree is deliberately
//! `rustls-no-provider` everywhere (ureq, reqwest, axum-server), so the
//! provider is installed explicitly at each TLS door. This crate is that
//! provider: ring's cipher suites, signature verification, RNG and key
//! loading — the parts with decades of review — with the one thing ring
//! cannot do, post-quantum key exchange, written here as the RFC 10024
//! hybrid of ring's X25519 and RustCrypto's pure-Rust ML-KEM-768 (`ml-kem`).
//!
//! Every door — `scratchy-tls`'s ureq agents, `scratchy-serving-api`'s
//! TLS server, the e2e entry points that install a process default for
//! reqwest — takes its provider from [`crypto_provider`]. A second
//! provider construction anywhere in the tree is a defect.
//!
//! # The hybrid group
//!
//! [`X25519MlKem768`] implements the `x25519mlkem768` group of RFC 10024
//! (PQ/T Hybrid Key Agreement for TLS 1.3, Standards Track, August 2026):
//!
//! - the client share is the ML-KEM-768 encapsulation key (1184 bytes)
//!   followed by the X25519 share (32) — encap key first, the reverse of
//!   the group's naming, per the RFC's "historical reasons";
//! - the server share is the ML-KEM ciphertext (1088) followed by the
//!   server's X25519 share (32);
//! - the shared secret is the ML-KEM secret (32) concatenated with the
//!   X25519 secret (32) — ML-KEM first, chosen so the FIPS-certifiable
//!   component leads.
//!
//! The client path ([`SupportedKxGroup::start`] then
//! [`ActiveKeyExchange::complete`]) generates the ML-KEM keypair and
//! decapsulates the server's ciphertext. The server path overrides
//! [`SupportedKxGroup::start_and_complete`] — a KEM's server side has a
//! data dependency on the client's share (it encapsulates against the
//! encapsulation key), which the trait's default `start()`-then-
//! `complete()` sequencing cannot express.
//!
//! # Secret handling
//!
//! Every secret this crate holds is zeroized on drop: the keygen seed
//! (it determines the decapsulation key) in `Zeroizing`, the ML-KEM
//! decapsulation key and shared secret by ml-kem's `zeroize` feature
//! (`ZeroizeOnDrop`), ring's X25519 ephemeral keys, and rustls's
//! `SharedSecret`, which zeroizes the final concatenation. The X25519
//! secret is written once, straight into that concatenation's buffer,
//! which is `Zeroizing` until `SharedSecret` takes it over.
//!
//! # The transcribed table
//!
//! `SUPPORTED_SIG_ALGS` below is transcribed from rustls's (last re-diffed
//! at 0.23.49) private `crypto::ring::SUPPORTED_SIG_ALGS` — the one piece of the
//! deprecated `default_provider` that has no public path. It is the
//! tree's law, not a copy of a law: rustls offers no public accessor, so
//! this is the one place the webpki-on-ring signature-verification
//! capability is stated. When bumping rustls, re-diff this table against
//! `rustls/src/crypto/ring/mod.rs` — a silently stale table verifies fewer
//! certificate types than rustls's ring provider would.
//!
//! # Group preference
//!
//! `kx_groups` is `X25519MLKEM768`, then X25519, then secp384r1 and
//! secp256r1 — X25519 deliberately ahead of ring's own order (secp384r1
//! first). rustls's default `KeyShareSelector` (`PostQuantumAndClassical`)
//! sends a key share for the first post-quantum group and the first
//! classical one, so a client hello carries the hybrid and X25519 — the
//! X25519 share taken from the hybrid's (`hybrid_component`), at no second
//! key exchange. Classical servers that prefer X25519 (github.com,
//! CloudFront — the Hub's `cdn-lfs.hf.co` — and amazon.com, measured at
//! rustls 0.23.49) complete on it in one round trip; with secp384r1 as the
//! first classical group instead, github.com answers HelloRetryRequest.
//! The one server this order sends a HelloRetryRequest to is a classical
//! rustls (≥ 0.23.49) server offering secp384r1: it ranks secp384r1 above
//! X25519 whatever the client's order.

use std::sync::{Arc, LazyLock};

use ml_kem::kem::{Decapsulate, Encapsulate, KeyExport};
use ml_kem::{DecapsulationKey768, EncapsulationKey768};
use rustls::crypto::{
    ActiveKeyExchange, CompletedKeyExchange, CryptoProvider, GetRandomFailed, KeyProvider,
    SecureRandom, SharedSecret, SupportedKxGroup, WebPkiSupportedAlgorithms,
};
use rustls::pki_types::PrivateKeyDer;
use rustls::sign::SigningKey;
use rustls::{Error, NamedGroup, ProtocolVersion, SignatureScheme};
// The `rustls-webpki` package's library is named `webpki`.
use webpki::ring as webpki_algs;
use zeroize::Zeroizing;

/// ML-KEM-768 encapsulation key size (FIPS 203): the first 1184 bytes of
/// the client share, and the client half of the server's encapsulation.
const MLKEM768_ENCAP_KEY_LEN: usize = 1184;
/// ML-KEM-768 ciphertext size (FIPS 203): the first 1088 bytes of the
/// server share.
const MLKEM768_CIPHERTEXT_LEN: usize = 1088;

/// The tree's one `CryptoProvider`: ring's suites and verification, with
/// the RFC 10024 [`X25519MlKem768`] hybrid preferred for key exchange.
///
/// Consumed by every TLS door — see the crate docs. Built once per process
/// and shared: every door takes the same `Arc` (rustls's configs and ureq
/// hold the provider as one), so a door costs a refcount, not two `Vec`s
/// and a box. Callers that need the process default take
/// [`install_default`].
pub fn crypto_provider() -> Arc<CryptoProvider> {
    Arc::clone(&PROVIDER)
}

static PROVIDER: LazyLock<Arc<CryptoProvider>> = LazyLock::new(|| {
    Arc::new(CryptoProvider {
        cipher_suites: rustls::crypto::ring::DEFAULT_CIPHER_SUITES.to_vec(),
        // X25519 second, ahead of ring's own order: the first classical
        // group is the one the client sends a share for, and X25519's
        // comes free from the hybrid — see the crate docs' "Group
        // preference".
        kx_groups: vec![
            &X25519MlKem768,
            rustls::crypto::ring::kx_group::X25519,
            rustls::crypto::ring::kx_group::SECP384R1,
            rustls::crypto::ring::kx_group::SECP256R1,
        ],
        signature_verification_algorithms: SUPPORTED_SIG_ALGS,
        secure_random: &Ring,
        key_provider: &Ring,
    })
});

/// Install [`crypto_provider`] as the process default rustls provider —
/// the entry points whose HTTP client (reqwest, built `rustls-no-provider`)
/// has no provider argument of its own call this once. The `Err` arm is
/// rustls's conflict signal (it hands the provider back, boxed, when
/// another one already holds the default); call sites that race an earlier
/// install discard it, as they did `ring::default_provider`'s. A default
/// already in place is returned before anything is built, so the entry
/// points that call this on every client cost nothing after the first.
pub fn install_default() -> Result<(), Arc<CryptoProvider>> {
    if let Some(installed) = CryptoProvider::get_default() {
        return Err(Arc::clone(installed));
    }
    CryptoProvider::clone(&PROVIDER).install_default()
}

/// The `x25519mlkem768` key exchange group of RFC 10024: X25519 from ring,
/// ML-KEM-768 from RustCrypto's `ml-kem`, shared secret
/// ML-KEM ‖ X25519. See the crate docs for the wire format and secret
/// handling.
#[derive(Debug)]
pub struct X25519MlKem768;

impl SupportedKxGroup for X25519MlKem768 {
    fn name(&self) -> NamedGroup {
        NamedGroup::X25519MLKEM768
    }

    /// RFC 10024 is a TLS 1.3 mechanism: its shares ride the key_share
    /// extension, which TLS 1.2 has no slot for.
    fn usable_for_version(&self, version: ProtocolVersion) -> bool {
        version == ProtocolVersion::TLSv1_3
    }

    /// The client path: generate the ML-KEM keypair from a ring-served
    /// seed (its encapsulation key is the client share's first half) and
    /// the X25519 ephemeral.
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        let secret_key = DecapsulationKey768::from_seed((*random_seed::<64>()?).into());
        let x25519 = x25519_generate()?;

        let mut pub_key = Vec::with_capacity(MLKEM768_ENCAP_KEY_LEN + 32);
        pub_key.extend_from_slice(secret_key.encapsulation_key().to_bytes().as_ref());
        pub_key.extend_from_slice(x25519_public(&x25519)?.as_ref());

        Ok(Box::new(Active {
            mlkem_secret_key: secret_key,
            x25519,
            pub_key,
        }))
    }

    /// The server path: encapsulate against the client's ML-KEM
    /// encapsulation key and agree X25519 with the client's share. The
    /// trait's default implementation cannot serve a KEM — it would
    /// generate a keypair and then treat the client share as a ciphertext.
    fn start_and_complete(&self, peer_pub_key: &[u8]) -> Result<CompletedKeyExchange, Error> {
        if peer_pub_key.len() != MLKEM768_ENCAP_KEY_LEN + 32 {
            return Err(Error::General(
                "x25519mlkem768: bad client share length".into(),
            ));
        }
        let (encap_key, x25519_share) = peer_pub_key.split_at(MLKEM768_ENCAP_KEY_LEN);
        let encap_key: &[u8; MLKEM768_ENCAP_KEY_LEN] =
            encap_key.try_into().expect("length checked above");

        // FIPS 203 §7.2/§7.3: `new` refuses a non-canonical encapsulation
        // key, so the server never encapsulates against a malformed one.
        let encap_key = EncapsulationKey768::new(&(*encap_key).into()).map_err(|_| {
            Error::General("x25519mlkem768: malformed ML-KEM encapsulation key".into())
        })?;
        let (ciphertext, mlkem_secret) = encap_key.encapsulate_with_rng(&mut RingRng(ring_rng()));

        let x25519 = x25519_generate()?;
        let mut pub_key = Vec::with_capacity(MLKEM768_CIPHERTEXT_LEN + 32);
        pub_key.extend_from_slice(ciphertext.as_ref());
        pub_key.extend_from_slice(x25519_public(&x25519)?.as_ref());

        Ok(CompletedKeyExchange {
            group: self.name(),
            pub_key,
            secret: hybrid_secret(mlkem_secret.as_slice(), x25519, x25519_share)?,
        })
    }
}

/// The client half of an in-progress `x25519mlkem768` exchange: the
/// decapsulation key and X25519 ephemeral, both zeroized on drop (the
/// decapsulation key by ml-kem's `ZeroizeOnDrop`, the ephemeral by ring).
struct Active {
    mlkem_secret_key: DecapsulationKey768,
    x25519: ring::agreement::EphemeralPrivateKey,
    /// Our share: ML-KEM encapsulation key ‖ X25519 public key. Its X25519
    /// tail is lent out by `hybrid_component`, not copied.
    pub_key: Vec<u8>,
}

impl ActiveKeyExchange for Active {
    /// Our share: ML-KEM encapsulation key ‖ X25519 public key.
    fn pub_key(&self) -> &[u8] {
        &self.pub_key
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519MLKEM768
    }

    /// The client's completion: decapsulate the server's ciphertext and
    /// agree X25519 with the server's share. The peer share is the
    /// ML-KEM ciphertext (1088) followed by the X25519 share (32).
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        if peer_pub_key.len() != MLKEM768_CIPHERTEXT_LEN + 32 {
            return Err(Error::General(
                "x25519mlkem768: bad server share length".into(),
            ));
        }
        let (ciphertext, x25519_share) = peer_pub_key.split_at(MLKEM768_CIPHERTEXT_LEN);
        let ciphertext: &[u8; MLKEM768_CIPHERTEXT_LEN] =
            ciphertext.try_into().expect("length checked above");

        // ML-KEM decapsulation cannot fail (FIPS 203 implicit rejection
        // returns a pseudorandom secret), so there is no error path here.
        let mlkem_secret = self.mlkem_secret_key.decapsulate(&(*ciphertext).into());
        hybrid_secret(mlkem_secret.as_slice(), self.x25519, x25519_share)
    }

    /// The classical half of our share (what rustls's own aws-lc-rs
    /// `Hybrid` group returns): when the key-share selector picks X25519
    /// alongside the hybrid, rustls sends this as the X25519 share at no
    /// extra key exchange, and a server that chooses X25519 completes on it.
    fn hybrid_component(&self) -> Option<(NamedGroup, &[u8])> {
        Some((NamedGroup::X25519, &self.pub_key[MLKEM768_ENCAP_KEY_LEN..]))
    }

    /// The classical completion: the server chose our X25519 share, so the
    /// secret is X25519's alone and the ML-KEM half of `self` is dropped,
    /// zeroized, unused.
    fn complete_hybrid_component(
        self: Box<Self>,
        peer_pub_key: &[u8],
    ) -> Result<SharedSecret, Error> {
        // Nothing is written before the agreement can fail, so the buffer
        // needs no `Zeroizing` guard: it holds the secret only once it is
        // `SharedSecret`'s, which zeroizes it.
        let mut secret = Vec::with_capacity(32);
        x25519_agree_into(self.x25519, peer_pub_key, &mut secret)?;
        Ok(SharedSecret::from(secret))
    }
}

/// ml-kem takes its encapsulation randomness through `rand_core`; this
/// adapter serves it from ring's `SystemRandom`, the same entropy source
/// the provider's `SecureRandom` serves rustls — so no secret draw in the
/// tree has a second entropy source.
struct RingRng(ring::rand::SystemRandom);

impl rand_core::TryRng for RingRng {
    type Error = std::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let mut b = [0u8; 4];
        self.try_fill_bytes(&mut b)?;
        Ok(u32::from_ne_bytes(b))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let mut b = [0u8; 8];
        self.try_fill_bytes(&mut b)?;
        Ok(u64::from_ne_bytes(b))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        use ring::rand::SecureRandom as _;

        self.0
            .fill(dst)
            .expect("x25519mlkem768: SystemRandom failed");
        Ok(())
    }
}

impl rand_core::TryCryptoRng for RingRng {}

/// ring's X25519, for the classical half of the hybrid.
fn x25519_generate() -> Result<ring::agreement::EphemeralPrivateKey, Error> {
    ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::X25519, &ring_rng())
        .map_err(|_| Error::General("x25519mlkem768: X25519 keygen failed".into()))
}

/// The ephemeral's public key — its own 32 bytes of the client share.
fn x25519_public(
    ephemeral: &ring::agreement::EphemeralPrivateKey,
) -> Result<ring::agreement::PublicKey, Error> {
    ephemeral
        .compute_public_key()
        .map_err(|_| Error::General("x25519mlkem768: X25519 public key failed".into()))
}

/// Consume the ephemeral, agree with the peer's 32-byte X25519 share, and
/// append the secret to `out` — written once, straight from ring's stack
/// buffer into the caller's, with no intermediate copy.
fn x25519_agree_into(
    ephemeral: ring::agreement::EphemeralPrivateKey,
    peer_share: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    ring::agreement::agree_ephemeral(
        ephemeral,
        &ring::agreement::UnparsedPublicKey::new(&ring::agreement::X25519, peer_share),
        |secret| out.extend_from_slice(secret),
    )
    .map_err(|_| Error::General("x25519mlkem768: X25519 agreement failed".into()))
}

/// The hybrid's shared secret, ML-KEM ‖ X25519, assembled in the one
/// buffer `SharedSecret` takes over. The buffer is `Zeroizing` until the
/// handover, so an X25519 failure after the ML-KEM half is written still
/// wipes it; the handover moves the allocation, it does not copy it.
fn hybrid_secret(
    mlkem_secret: &[u8],
    x25519: ring::agreement::EphemeralPrivateKey,
    peer_x25519_share: &[u8],
) -> Result<SharedSecret, Error> {
    let mut secret = Zeroizing::new(Vec::with_capacity(64));
    secret.extend_from_slice(mlkem_secret);
    x25519_agree_into(x25519, peer_x25519_share, &mut secret)?;
    Ok(SharedSecret::from(std::mem::take(&mut *secret)))
}

fn ring_rng() -> ring::rand::SystemRandom {
    ring::rand::SystemRandom::new()
}

/// A fresh seed for ml-kem's deterministic keygen (`from_seed` takes 64
/// bytes), drawn from ring's `SystemRandom` — the same entropy source the
/// provider's `SecureRandom` serves rustls. The seed determines the
/// decapsulation key, so it is zeroized on drop like every other secret
/// this crate touches.
fn random_seed<const N: usize>() -> Result<Zeroizing<[u8; N]>, Error> {
    use ring::rand::SecureRandom as _;

    let mut seed = Zeroizing::new([0u8; N]);
    ring_rng()
        .fill(&mut seed[..])
        .map_err(|_| Error::General("x25519mlkem768: SystemRandom failed".into()))?;
    Ok(seed)
}

/// ring's randomness and key loading, the two provider fields rustls
/// leaves no public constructor for (they were `&Ring` inside the
/// deprecated `default_provider`).
#[derive(Debug)]
struct Ring;

impl SecureRandom for Ring {
    fn fill(&self, buf: &mut [u8]) -> Result<(), GetRandomFailed> {
        use ring::rand::SecureRandom as _;

        ring_rng().fill(buf).map_err(|_| GetRandomFailed)
    }
}

impl KeyProvider for Ring {
    fn load_private_key(
        &self,
        key_der: PrivateKeyDer<'static>,
    ) -> Result<Arc<dyn SigningKey>, Error> {
        rustls::crypto::ring::sign::any_supported_type(&Zeroizing::new(key_der))
    }
}

/// The webpki signature-verification algorithms ring offers, and how they
/// map to TLS `SignatureScheme`s. Transcribed from rustls's (0.23.49)
/// private `crypto::ring::SUPPORTED_SIG_ALGS` — see the crate docs: re-diff
/// it against `rustls/src/crypto/ring/mod.rs` on every rustls bump.
static SUPPORTED_SIG_ALGS: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[
        webpki_algs::ECDSA_P256_SHA256,
        webpki_algs::ECDSA_P256_SHA384,
        webpki_algs::ECDSA_P384_SHA256,
        webpki_algs::ECDSA_P384_SHA384,
        webpki_algs::ED25519,
        webpki_algs::RSA_PSS_2048_8192_SHA256_LEGACY_KEY,
        webpki_algs::RSA_PSS_2048_8192_SHA384_LEGACY_KEY,
        webpki_algs::RSA_PSS_2048_8192_SHA512_LEGACY_KEY,
        webpki_algs::RSA_PKCS1_2048_8192_SHA256,
        webpki_algs::RSA_PKCS1_2048_8192_SHA384,
        webpki_algs::RSA_PKCS1_2048_8192_SHA512,
        webpki_algs::RSA_PKCS1_2048_8192_SHA256_ABSENT_PARAMS,
        webpki_algs::RSA_PKCS1_2048_8192_SHA384_ABSENT_PARAMS,
        webpki_algs::RSA_PKCS1_2048_8192_SHA512_ABSENT_PARAMS,
    ],
    mapping: &[
        // Note: for TLS1.2 the curve is not fixed by SignatureScheme. For TLS1.3 it is.
        (
            SignatureScheme::ECDSA_NISTP384_SHA384,
            &[
                webpki_algs::ECDSA_P384_SHA384,
                webpki_algs::ECDSA_P256_SHA384,
            ],
        ),
        (
            SignatureScheme::ECDSA_NISTP256_SHA256,
            &[
                webpki_algs::ECDSA_P256_SHA256,
                webpki_algs::ECDSA_P384_SHA256,
            ],
        ),
        (SignatureScheme::ED25519, &[webpki_algs::ED25519]),
        (
            SignatureScheme::RSA_PSS_SHA512,
            &[webpki_algs::RSA_PSS_2048_8192_SHA512_LEGACY_KEY],
        ),
        (
            SignatureScheme::RSA_PSS_SHA384,
            &[webpki_algs::RSA_PSS_2048_8192_SHA384_LEGACY_KEY],
        ),
        (
            SignatureScheme::RSA_PSS_SHA256,
            &[webpki_algs::RSA_PSS_2048_8192_SHA256_LEGACY_KEY],
        ),
        (
            SignatureScheme::RSA_PKCS1_SHA512,
            &[webpki_algs::RSA_PKCS1_2048_8192_SHA512],
        ),
        (
            SignatureScheme::RSA_PKCS1_SHA384,
            &[webpki_algs::RSA_PKCS1_2048_8192_SHA384],
        ),
        (
            SignatureScheme::RSA_PKCS1_SHA256,
            &[webpki_algs::RSA_PKCS1_2048_8192_SHA256],
        ),
    ],
};

#[cfg(test)]
mod tests {
    use super::*;

    /// One full exchange, both directions of the trait: the client
    /// starts, the server completes from the client's share, the client
    /// completes from the server's — and both sides must derive the same
    /// 64-byte secret.
    #[test]
    fn a_hybrid_exchange_agrees_on_both_sides() {
        let client = X25519MlKem768.start().unwrap();
        let server = X25519MlKem768.start_and_complete(client.pub_key()).unwrap();
        let client_secret = client.complete(&server.pub_key).unwrap();

        assert_eq!(client_secret.secret_bytes(), server.secret.secret_bytes());
        assert_eq!(client_secret.secret_bytes().len(), 64);
        assert_eq!(server.pub_key.len(), MLKEM768_CIPHERTEXT_LEN + 32);
    }

    /// A truncated server share is refused, not decapsulated.
    #[test]
    fn a_short_server_share_is_refused() {
        let client = X25519MlKem768.start().unwrap();
        assert!(client.complete(&[0u8; 8]).is_err());
    }

    /// A truncated client share is refused before encapsulation.
    #[test]
    fn a_short_client_share_is_refused() {
        assert!(X25519MlKem768.start_and_complete(&[0u8; 8]).is_err());
    }

    /// A non-canonical encapsulation key is refused per FIPS 203 §7.2: the
    /// first t-vector coefficients decode to 4095, past the modulus q=3329,
    /// so re-encoding round-trips to different bytes. (An all-`0` key is
    /// *not* malformed — it is canonically encoded, merely weak, and the
    /// §7.2 check rightly passes it.)
    #[test]
    fn a_malformed_encapsulation_key_is_refused() {
        let mut share = [0u8; MLKEM768_ENCAP_KEY_LEN + 32];
        share[..16].fill(0xFF);
        share[MLKEM768_ENCAP_KEY_LEN..].fill(9);
        assert!(X25519MlKem768.start_and_complete(&share).is_err());
    }

    /// `hybrid_component`'s contract, which rustls relies on when a
    /// key-share selector picks both the hybrid and X25519: the component
    /// is the X25519 tail of the hybrid share, and completing on it agrees
    /// with ring's own X25519 server side.
    #[test]
    fn the_x25519_component_agrees_with_a_classical_server() {
        let client = X25519MlKem768.start().unwrap();
        let (group, share) = client.hybrid_component().unwrap();
        assert_eq!(group, NamedGroup::X25519);
        assert_eq!(share, &client.pub_key()[MLKEM768_ENCAP_KEY_LEN..]);

        let server = rustls::crypto::ring::kx_group::X25519
            .start_and_complete(share)
            .unwrap();
        let client_secret = client.complete_hybrid_component(&server.pub_key).unwrap();
        assert_eq!(client_secret.secret_bytes(), server.secret.secret_bytes());
    }
}

#[cfg(test)]
mod handshake_tests {
    use super::*;

    /// A full rustls 1.3 handshake, client against server, both sides on
    /// [`crypto_provider`] over an in-memory pipe — proving the provider
    /// composes through rustls itself, and that the two sides negotiate
    /// the RFC 10024 hybrid rather than falling back to a classical group.
    #[test]
    fn a_full_rustls_handshake_negotiates_the_hybrid() {
        let (client, server) = handshake(crypto_provider().kx_groups.clone());

        assert_eq!(
            client.negotiated_key_exchange_group().unwrap().name(),
            NamedGroup::X25519MLKEM768
        );
        assert_eq!(
            server.negotiated_key_exchange_group().unwrap().name(),
            NamedGroup::X25519MLKEM768
        );
    }

    /// The regression the audit caught: a client on `crypto_provider()`
    /// against a classical server that prefers X25519 (github.com,
    /// CloudFront) must complete on X25519 in a single round trip —
    /// `Full`, not `FullWithHelloRetryRequest` — because the default
    /// key-share selector sends X25519's share, out of the hybrid's,
    /// beside the hybrid. The in-process stand-in is a rustls server
    /// without secp384r1: rustls ≥ 0.23.49 ranks secp384r1 above X25519
    /// whatever the client's order (the one classical server this
    /// provider's order sends a HelloRetryRequest to — crate docs).
    #[test]
    fn a_classical_server_needs_no_hello_retry_request() {
        let (client, server) = handshake(vec![
            rustls::crypto::ring::kx_group::X25519,
            rustls::crypto::ring::kx_group::SECP256R1,
        ]);

        assert_eq!(
            client.negotiated_key_exchange_group().unwrap().name(),
            NamedGroup::X25519
        );
        assert_eq!(client.handshake_kind(), Some(rustls::HandshakeKind::Full));
        assert_eq!(server.handshake_kind(), Some(rustls::HandshakeKind::Full));
    }

    /// A TLS 1.3 handshake run to completion over an in-memory pipe: the
    /// client on `crypto_provider()` with rustls's default key-share
    /// selector, the server on `crypto_provider()` with its `kx_groups`
    /// replaced, both sharing one self-signed certificate.
    fn handshake(
        server_kx_groups: Vec<&'static dyn SupportedKxGroup>,
    ) -> (rustls::ClientConnection, rustls::ServerConnection) {
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let cert_der = cert.cert.der().clone();
        let key_der = rustls::pki_types::PrivateKeyDer::from(
            rustls::pki_types::PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()),
        );

        let mut roots = rustls::RootCertStore::empty();
        roots.add(cert_der.clone()).unwrap();
        let client_config = rustls::ClientConfig::builder_with_provider(crypto_provider())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();

        let mut server_provider = CryptoProvider::clone(&crypto_provider());
        server_provider.kx_groups = server_kx_groups;
        let server_config = rustls::ServerConfig::builder_with_provider(Arc::new(server_provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .unwrap();

        let mut client =
            rustls::ClientConnection::new(Arc::new(client_config), "localhost".try_into().unwrap())
                .unwrap();
        let mut server = rustls::ServerConnection::new(Arc::new(server_config)).unwrap();
        while client.is_handshaking() || server.is_handshaking() {
            transfer(&mut client, &mut server);
            transfer(&mut server, &mut client);
        }
        (client, server)
    }

    /// One direction of the in-memory pipe: everything `from` wants to
    /// write feeds `to`'s reader, then `to` processes it.
    fn transfer<A, B>(
        from: &mut rustls::ConnectionCommon<A>,
        to: &mut rustls::ConnectionCommon<B>,
    ) {
        let mut wire = Vec::new();
        while from.wants_write() {
            from.write_tls(&mut wire).unwrap();
        }
        let mut wire = wire.as_slice();
        while !wire.is_empty() {
            let consumed = to.read_tls(&mut wire).unwrap();
            assert!(consumed > 0, "peer stopped reading mid-handshake");
            to.process_new_packets().unwrap();
        }
    }
}
