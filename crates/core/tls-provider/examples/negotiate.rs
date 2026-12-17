//! A real TLS 1.3 handshake through this provider against a live host.
//!
//! `cargo run -p scratchy-tls-provider --example negotiate -- cloudflare.com`
//! prints the key-exchange group that was actually negotiated, so the PQ
//! claim is checked against the wire and not only against fixtures.

use std::sync::Arc;

fn main() {
    let host = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "cloudflare.com".to_string());
    let port: u16 = std::env::args()
        .nth(2)
        .map(|p| p.parse().expect("port"))
        .unwrap_or(443);

    let provider = scratchy_tls_provider::crypto_provider();
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls 1.3")
        .with_root_certificates(roots)
        .with_no_client_auth();

    let server = format!("{host}:{port}");
    let mut sock = std::net::TcpStream::connect(&server).expect("tcp connect");
    let mut conn = rustls::ClientConnection::new(
        Arc::new(config),
        rustls::pki_types::ServerName::try_from(host.clone())
            .expect("dns name")
            .to_owned(),
    )
    .expect("client connection");
    let mut tls = rustls::Stream::new(&mut conn, &mut sock);

    use std::io::{Read, Write};
    tls.write_all(
        format!("GET / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .expect("write request");
    let mut buf = [0u8; 512];
    let n = tls.read(&mut buf).expect("read response");
    let first_line = String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or_default()
        .to_string();

    println!("host            {host}");
    println!(
        "negotiated kx   {:?}",
        tls.conn.negotiated_key_exchange_group().unwrap().name()
    );
    println!("tls version     {:?}", tls.conn.protocol_version().unwrap());
    println!("handshake kind  {:?}", tls.conn.handshake_kind().unwrap());
    println!("http reply      {first_line}");
}
