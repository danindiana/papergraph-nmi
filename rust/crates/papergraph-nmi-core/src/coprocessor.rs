//! Zero-dependency authenticated HTTP/1.1 client for the Dual Tenstorrent Grayskull
//! (`e150 + e75`) Neural Indexing Coprocessor with backoff circuit breaker and RFC 4648 Base64 codec.
//!
//! Direct Rust migration of `scripts/pgis_nmi/nmi_coprocessor.py`.

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug)]
struct CircuitState {
    unhealthy_until: Option<Instant>,
    last_error: String,
}

pub struct CoprocessorClient {
    host: String,
    port: u16,
    token: String,
    timeout: Duration,
    circuit: Mutex<CircuitState>,
}

fn contains_crlf_or_ctrl(s: &str) -> bool {
    s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl CoprocessorClient {
    /// Parse an HTTP base URL like `http://127.0.0.1:8889` or `http://192.168.1.204:8889`.
    /// Rejects CR/LF/NUL characters in host or token to prevent HTTP header injection.
    pub fn new(base_url: &str, token: impl Into<String>, timeout_s: u64) -> io::Result<Self> {
        let tok = token.into();
        if contains_crlf_or_ctrl(base_url) || contains_crlf_or_ctrl(&tok) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Refusing control/CRLF characters in coprocessor URL or bearer token",
            ));
        }
        let trimmed = base_url
            .trim()
            .trim_start_matches("http://")
            .trim_end_matches('/');
        let (host, port) = match trimmed.rsplit_once(':') {
            Some((h, p)) => (
                h.to_string(),
                p.parse::<u16>()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?,
            ),
            None => (trimmed.to_string(), 80),
        };
        if host.is_empty() || host.contains('/') || host.contains(' ') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid coprocessor host",
            ));
        }
        Ok(Self {
            host,
            port,
            token: tok,
            timeout: Duration::from_secs(timeout_s.max(1)),
            circuit: Mutex::new(CircuitState {
                unhealthy_until: None,
                last_error: String::new(),
            }),
        })
    }

    pub fn last_error(&self) -> String {
        self.circuit
            .lock()
            .map(|c| c.last_error.clone())
            .unwrap_or_default()
    }

    fn check_circuit(&self) -> io::Result<()> {
        if let Ok(c) = self.circuit.lock() {
            if let Some(until) = c.unhealthy_until {
                if Instant::now() < until {
                    return Err(io::Error::new(
                        io::ErrorKind::ConnectionRefused,
                        format!("Coprocessor circuit open: {}", c.last_error),
                    ));
                }
            }
        }
        Ok(())
    }

    fn mark_ok(&self) {
        if let Ok(mut c) = self.circuit.lock() {
            c.unhealthy_until = None;
            c.last_error.clear();
        }
    }

    fn mark_err(&self, msg: &str, cooldown_s: u64) {
        if let Ok(mut c) = self.circuit.lock() {
            c.last_error = msg.to_string();
            c.unhealthy_until = Some(Instant::now() + Duration::from_secs(cooldown_s));
        }
    }

    fn request(&self, method: &str, path: &str, body: Option<&[u8]>) -> io::Result<(u16, String)> {
        if !path.starts_with('/') || contains_crlf_or_ctrl(path) || path.contains(' ') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid HTTP request path",
            ));
        }
        self.check_circuit()?;
        let addr_str = format!("{}:{}", self.host, self.port);
        let addr = addr_str
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::AddrNotAvailable, "Unresolved host"))?;

        let mut stream = match TcpStream::connect_timeout(&addr, self.timeout) {
            Ok(s) => s,
            Err(e) => {
                self.mark_err(&e.to_string(), 5);
                return Err(e);
            }
        };
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;

        let payload = body.unwrap_or(&[]);
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nAccept: application/json\r\nConnection: close\r\n",
            self.host, self.port
        );
        if !self.token.is_empty() {
            req.push_str(&format!("Authorization: Bearer {}\r\n", self.token));
        }
        if !payload.is_empty() {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                payload.len()
            ));
        }
        req.push_str("\r\n");

        stream.write_all(req.as_bytes())?;
        if !payload.is_empty() {
            stream.write_all(payload)?;
        }
        stream.flush()?;

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, resp_body) = text
            .split_once("\r\n\r\n")
            .unwrap_or((text.as_str(), ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);

        if (200..300).contains(&status) {
            self.mark_ok();
        } else {
            self.mark_err(&format!("HTTP {status}"), 3);
        }
        Ok((status, resp_body.to_string()))
    }

    pub fn health(&self) -> io::Result<(u16, String)> {
        self.request("GET", "/health", None)
    }

    pub fn telemetry(&self) -> io::Result<(u16, String)> {
        self.request("GET", "/telemetry", None)
    }

    /// Submit a batch of texts to `POST /embed` on the Dual Grayskull coprocessor.
    pub fn embed_texts_json(
        &self,
        texts: &[&str],
        seq_len: u32,
        prefix: &str,
        format: &str,
    ) -> io::Result<(u16, String)> {
        let mut payload = String::from("{\"texts\":[");
        for (idx, t) in texts.iter().enumerate() {
            if idx > 0 {
                payload.push(',');
            }
            payload.push_str(&escape_json_str(t));
        }
        payload.push_str(&format!(
            "],\"seq_len\":{seq_len},\"prefix\":{},\"format\":{}}}",
            escape_json_str(prefix),
            escape_json_str(format)
        ));
        self.request("POST", "/embed", Some(payload.as_bytes()))
    }

    /// Submit `Q @ K^T` dense cosine similarity to `POST /similarity` on Grayskull silicon.
    pub fn similarity_json(
        &self,
        q_f32: &[f32],
        q_rows: usize,
        k_f32: &[f32],
        k_rows: usize,
        dim: usize,
        top_k: usize,
    ) -> io::Result<(u16, String)> {
        let q_bytes: Vec<u8> = q_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let k_bytes: Vec<u8> = k_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let payload = format!(
            "{{\"q_rows\":{q_rows},\"k_rows\":{k_rows},\"dim\":{dim},\"top_k\":{top_k},\
             \"queries_f32_b64\":\"{}\",\"keys_f32_b64\":\"{}\"}}",
            base64_encode(&q_bytes),
            base64_encode(&k_bytes)
        );
        self.request("POST", "/similarity", Some(payload.as_bytes()))
    }

    /// Submit orthogonal ABTT projection `X @ P` to `POST /project` on Grayskull silicon.
    pub fn project_json(
        &self,
        x_f32: &[f32],
        rows: usize,
        d_in: usize,
        p_f32: &[f32],
        d_out: usize,
        l2_normalize: bool,
    ) -> io::Result<(u16, String)> {
        let x_bytes: Vec<u8> = x_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p_bytes: Vec<u8> = p_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let payload = format!(
            "{{\"rows\":{rows},\"d_in\":{d_in},\"d_out\":{d_out},\"l2_normalize\":{l2_normalize},\
             \"vectors_f32_b64\":\"{}\",\"proj_f32_b64\":\"{}\"}}",
            base64_encode(&x_bytes),
            base64_encode(&p_bytes)
        );
        self.request("POST", "/project", Some(payload.as_bytes()))
    }
}

/// Minimal RFC 4648 Base64 encoder for float32/float16 wire payloads.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Minimal RFC 4648 Base64 decoder for Grayskull `/embed` and `/project` binary responses.
pub fn base64_decode(input: &str) -> io::Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !clean.len().is_multiple_of(4) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Base64 length",
        ));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let chunks = clean.as_chunks::<4>().0;
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        if (chunk[2] == b'=' || chunk[3] == b'=') && !is_last {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Non-trailing Base64 padding",
            ));
        }
        if chunk[2] == b'=' && chunk[3] != b'=' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed Base64 padding",
            ));
        }
        let v0 = val(chunk[0]).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "b64"))?;
        let v1 = val(chunk[1]).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "b64"))?;
        out.push((v0 << 2) | (v1 >> 4));
        if chunk[2] != b'=' {
            let v2 =
                val(chunk[2]).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "b64"))?;
            out.push((v1 << 4) | (v2 >> 2));
            if chunk[3] != b'=' {
                let v3 = val(chunk[3])
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "b64"))?;
                out.push((v2 << 6) | v3);
            }
        }
    }
    Ok(out)
}
