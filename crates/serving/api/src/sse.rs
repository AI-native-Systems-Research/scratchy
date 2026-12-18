// SPDX-License-Identifier: Apache-2.0

//! Server-sent events: the one framer every streaming endpoint answers with.
//!
//! A stream's events are written into one buffer the stream keeps: each body frame is the bytes
//! written since the last ([`BytesMut::split`]), and once hyper has sent a frame and dropped it,
//! the buffer writes the next over the same allocation. A delta's events cost no allocation of
//! their own.

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use axum::body::Body;
use axum::response::{IntoResponse, Response};
use bytes::{BufMut, Bytes, BytesMut};
use http_body::Frame;
use serde::Serialize;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::{Instant, Sleep};

use crate::engine::StreamDelta;
use crate::protocol::{ChunkHead, StreamChunk, UsageInfo};

/// How long a stream stays silent before it sends a keep-alive comment.
const KEEP_ALIVE_EVERY: Duration = Duration::from_secs(15);

/// The keep-alive comment: an empty one.
const KEEP_ALIVE: &[u8] = b":\n\n";

/// Writes a stream's events into its buffer.
pub(crate) struct SseWriter<'a>(&'a mut BytesMut);

impl SseWriter<'_> {
    /// An event whose data is `data` as compact JSON, named `event` when given:
    /// `event: <event>\n`, then `data: <json>\n\n`.
    ///
    /// Compact JSON escapes every line break inside its strings and writes none between its
    /// tokens, so the data is one `data:` line. A value that fails to serialize sends empty data.
    pub(crate) fn json(&mut self, event: Option<&'static str>, data: &impl Serialize) {
        if let Some(event) = event {
            self.0.put_slice(b"event: ");
            self.0.put_slice(event.as_bytes());
            self.0.put_u8(b'\n');
        }
        self.data(|out| serde_json::to_writer(out, data));
    }

    /// An OpenAI stream's chunk, unnamed: `head`'s stream's `choices`, and its `usage` when
    /// given ([`ChunkHead::write`]).
    pub(crate) fn chunk<R: StreamChunk>(
        &mut self,
        head: &ChunkHead<R>,
        choices: &[R::Choice<'_>],
        usage: Option<&UsageInfo>,
    ) {
        self.data(|out| head.write(out, choices, usage));
    }

    /// `data: <json>\n\n`, the JSON `write` writes; empty data when it fails.
    fn data(
        &mut self,
        write: impl FnOnce(bytes::buf::Writer<&mut BytesMut>) -> serde_json::Result<()>,
    ) {
        self.0.put_slice(b"data: ");
        let start = self.0.len();
        if write((&mut *self.0).writer()).is_err() {
            self.0.truncate(start);
        }
        self.0.put_slice(b"\n\n");
    }

    /// The `[DONE]` event an OpenAI stream ends with.
    pub(crate) fn done(&mut self) {
        self.0.put_slice(b"data: [DONE]\n\n");
    }
}

/// Whether a source has more events to write.
pub(crate) enum Polled {
    /// It wrote what was ready (perhaps nothing) and has more to come.
    More,
    /// It wrote its last events.
    Ended,
}

/// What a stream's events come from.
pub(crate) trait SseSource: Send + Unpin + 'static {
    /// Write the events ready now into `out`.
    fn poll_events(&mut self, cx: &mut Context<'_>, out: &mut SseWriter<'_>) -> Poll<Polled>;
}

/// The events a stream of engine deltas makes, one delta at a time.
pub(crate) trait DeltaEvents: Send + Unpin + 'static {
    /// Write the events `delta` makes.
    fn delta(&mut self, delta: StreamDelta, out: &mut SseWriter<'_>);

    /// Write the events that follow the last delta.
    fn finish(&mut self, out: &mut SseWriter<'_>);
}

/// A source that frames the engine's deltas for one request with `E`.
pub(crate) struct Deltas<E> {
    rx: UnboundedReceiver<StreamDelta>,
    events: E,
}

impl<E: DeltaEvents> SseSource for Deltas<E> {
    fn poll_events(&mut self, cx: &mut Context<'_>, out: &mut SseWriter<'_>) -> Poll<Polled> {
        match ready!(self.rx.poll_recv(cx)) {
            Some(delta) => {
                self.events.delta(delta, out);
                Poll::Ready(Polled::More)
            }
            None => {
                self.events.finish(out);
                Poll::Ready(Polled::Ended)
            }
        }
    }
}

/// A source whose every event is written before the stream starts.
pub(crate) struct Written;

impl SseSource for Written {
    fn poll_events(&mut self, _cx: &mut Context<'_>, _out: &mut SseWriter<'_>) -> Poll<Polled> {
        Poll::Ready(Polled::Ended)
    }
}

/// An SSE response body.
pub(crate) struct Sse<S> {
    source: S,
    /// Bytes written and not yet sent.
    buf: BytesMut,
    /// When the next keep-alive comment is due.
    keep_alive: Pin<Box<Sleep>>,
    /// Whether `source` wrote its last events.
    ended: bool,
}

impl<E: DeltaEvents> Sse<Deltas<E>> {
    /// The stream of `rx`'s deltas, framed by `events`.
    pub(crate) fn deltas(rx: UnboundedReceiver<StreamDelta>, events: E) -> Self {
        Self::new(Deltas { rx, events }, BytesMut::new())
    }
}

impl Sse<Written> {
    /// The stream of the events `write` writes, all at once.
    pub(crate) fn written(write: impl FnOnce(&mut SseWriter<'_>)) -> Self {
        let mut buf = BytesMut::new();
        write(&mut SseWriter(&mut buf));
        Self::new(Written, buf)
    }
}

impl<S: SseSource> Sse<S> {
    fn new(source: S, buf: BytesMut) -> Self {
        Self {
            source,
            buf,
            keep_alive: Box::pin(tokio::time::sleep(KEEP_ALIVE_EVERY)),
            ended: false,
        }
    }
}

impl<S: SseSource> http_body::Body for Sse<S> {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let this = self.get_mut();
        loop {
            if !this.ended {
                match this.source.poll_events(cx, &mut SseWriter(&mut this.buf)) {
                    Poll::Ready(Polled::More) => {}
                    Poll::Ready(Polled::Ended) => this.ended = true,
                    Poll::Pending if this.buf.is_empty() => {
                        ready!(this.keep_alive.as_mut().poll(cx));
                        this.buf.put_slice(KEEP_ALIVE);
                    }
                    Poll::Pending => {}
                }
            }
            if !this.buf.is_empty() {
                this.keep_alive
                    .as_mut()
                    .reset(Instant::now() + KEEP_ALIVE_EVERY);
                return Poll::Ready(Some(Ok(Frame::data(this.buf.split().freeze()))));
            }
            if this.ended {
                return Poll::Ready(None);
            }
        }
    }
}

impl<S: SseSource> IntoResponse for Sse<S> {
    fn into_response(self) -> Response {
        (
            [
                (http::header::CONTENT_TYPE, "text/event-stream"),
                (http::header::CACHE_CONTROL, "no-cache"),
            ],
            Body::new(self),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body::Body as _;
    use http_body_util::BodyExt;

    fn delta(index: u32, text: &str) -> StreamDelta {
        lent_delta(index, crate::engine::test_support::lent(text))
    }

    /// A delta whose text `text`'s lender lent.
    fn lent_delta(index: u32, text: crate::engine::DeltaText) -> StreamDelta {
        StreamDelta {
            index,
            text: Some(text),
            finish_reason: None,
            stop_reason: None,
            logprobs: None,
            tool_call_deltas: None,
            reasoning: None,
            usage: Default::default(),
        }
    }

    /// Frames each delta's text as a JSON string, named after its index, and ends with `[DONE]`.
    struct Texts;

    impl DeltaEvents for Texts {
        fn delta(&mut self, delta: StreamDelta, out: &mut SseWriter<'_>) {
            let event = if delta.index == 0 { None } else { Some("one") };
            out.json(event, &delta.text);
        }

        fn finish(&mut self, out: &mut SseWriter<'_>) {
            out.done();
        }
    }

    async fn body(response: Response) -> String {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn deltas_frame_as_axum_framed_them() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(delta(0, "a\nb")).unwrap();
        tx.send(delta(1, "c")).unwrap();
        drop(tx);
        let response = Sse::deltas(rx, Texts).into_response();
        assert_eq!(
            response.headers()[http::header::CONTENT_TYPE],
            "text/event-stream"
        );
        assert_eq!(response.headers()[http::header::CACHE_CONTROL], "no-cache");
        assert_eq!(
            body(response).await,
            "data: \"a\\nb\"\n\nevent: one\ndata: \"c\"\n\ndata: [DONE]\n\n"
        );
    }

    #[tokio::test]
    async fn written_events_are_the_whole_stream() {
        let sse = Sse::written(|out| {
            out.json(Some("ping"), &serde_json::json!({ "type": "ping" }));
            out.done();
        });
        assert_eq!(
            body(sse.into_response()).await,
            "event: ping\ndata: {\"type\":\"ping\"}\n\ndata: [DONE]\n\n"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_silent_stream_sends_keep_alives_until_it_ends() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sse = Sse::deltas(rx, Texts);
        let first = sse.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(&first[..], KEEP_ALIVE);
        tx.send(delta(0, "x")).unwrap();
        let next = sse.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(&next[..], b"data: \"x\"\n\n");
        drop(tx);
        let done = sse.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(&done[..], b"data: [DONE]\n\n");
        assert!(sse.frame().await.is_none());
    }

    /// Once its first frames have sized the buffer, a frame hyper has sent and dropped hands its
    /// bytes back, and each delta's text goes back to the one lender its step loop lends from:
    /// framing a delta allocates nothing.
    #[test]
    fn a_steady_delta_frames_without_allocating() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let _entered = runtime.enter();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sse = Sse::deltas(rx, Texts);
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let lender = std::sync::Arc::<crate::engine::TextLender>::default();
        let mut steady = 0;
        for step in 0..64 {
            tx.send(lent_delta(0, lender.lend("token"))).unwrap();
            let (frame, allocations) =
                crate::alloc_count::allocations(|| match Pin::new(&mut sse).poll_frame(&mut cx) {
                    Poll::Ready(Some(Ok(frame))) => frame.into_data().ok(),
                    _ => None,
                });
            assert_eq!(frame.as_deref(), Some(&b"data: \"token\"\n\n"[..]));
            drop(frame);
            if step >= 2 {
                steady += allocations;
            }
        }
        assert_eq!(steady, 0);
    }
}
