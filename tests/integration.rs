use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};

use parasail::brain::gemini_live::GeminiLiveBrain;
use parasail::brain::modular::ModularBrain;
use parasail::brain::openai_realtime::OpenAiRealtimeBrain;
use parasail::brain::tools::default_tools;
use parasail::brain::{
    BrainConfig, BrainEventIn, BrainEventOut, DriverKind, LiveBrain, ModularProvider,
};
use parasail::config::Config;
use parasail::mcp::McpServer;
use parasail::safety::{SafetyMode, SafetyState};
use parasail::session::DesktopRuntime;

fn test_brain_config(driver: DriverKind, endpoint: String) -> BrainConfig {
    BrainConfig {
        driver,
        model: None,
        endpoint: Some(endpoint),
        api_key: Some("test-secret-key".into()),
        voice_enabled: true,
        voice_name: Some("Charon".into()),
        system_prompt: "You are a test assistant.".into(),
        proactivity: true,
        proactive_video: false,
        modular_provider: ModularProvider::OpenAiCompat,
        speech_url: None,
        tools: default_tools(),
    }
}

#[tokio::test]
async fn gemini_live_setup_goaway_resume_tools_and_interrupt() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_setups: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_tool_responses: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));

    let setups_srv = seen_setups.clone();
    let tools_srv = seen_tool_responses.clone();

    let server_task = tokio::spawn(async move {
        // Connection #1: verify setup, issue sessionResumptionUpdate + goAway.
        let (tcp1, _) = listener.accept().await.unwrap();
        let mut ws1 = tokio_tungstenite::accept_async(tcp1).await.unwrap();
        let first = ws1.next().await.unwrap().unwrap();
        let setup1: Value = serde_json::from_str(first.to_text().unwrap()).unwrap();
        setups_srv.lock().await.push(setup1);

        ws1.send(Message::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        ws1.send(Message::Text(
            json!({ "sessionResumptionUpdate": { "newHandle": "handle-abc-123", "resumable": true } })
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        ws1.send(Message::Text(
            json!({ "goAway": { "timeLeft": "5s" } }).to_string().into(),
        ))
        .await
        .unwrap();
        let _ = ws1.close(None).await;

        // Connection #2: expect resumed handle in setup, send toolCall, await toolResponse, send interrupt + audio.
        let (tcp2, _) = listener.accept().await.unwrap();
        let mut ws2 = tokio_tungstenite::accept_async(tcp2).await.unwrap();
        let second = ws2.next().await.unwrap().unwrap();
        let setup2: Value = serde_json::from_str(second.to_text().unwrap()).unwrap();
        setups_srv.lock().await.push(setup2);

        ws2.send(Message::Text(
            json!({ "setupComplete": {} }).to_string().into(),
        ))
        .await
        .unwrap();
        ws2.send(Message::Text(
            json!({
                "toolCall": {
                    "functionCalls": [{
                        "id": "fc-1",
                        "name": "atspi_find",
                        "args": { "query": "Submit" }
                    }]
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();

        // Read client's toolResponse
        while let Some(Ok(msg)) = ws2.next().await {
            if let Ok(txt) = msg.to_text() {
                let v: Value = serde_json::from_str(txt).unwrap();
                if v.get("toolResponse").is_some() {
                    tools_srv.lock().await.push(v);
                    break;
                }
            }
        }

        // Send interrupted + audio chunk + transcript
        ws2.send(Message::Text(
            json!({ "serverContent": { "interrupted": true } })
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        ws2.send(Message::Text(
            json!({
                "serverContent": {
                    "turnComplete": true,
                    "modelTurn": {
                        "parts": [
                            { "inlineData": { "mimeType": "audio/pcm;rate=24000", "data": B64.encode(b"\x01\x02\x03\x04") } },
                            { "text": "Done clicking." }
                        ]
                    }
                }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
    });

    let url = format!("ws://{addr}/bidi");
    let mut brain = GeminiLiveBrain::connect(test_brain_config(DriverKind::GeminiLive, url))
        .await
        .unwrap();

    let mut saw_tool_call = false;
    let mut saw_interrupt = false;
    let mut saw_audio = false;
    let mut saw_transcript = false;

    for _ in 0..20 {
        let ev = tokio::time::timeout(Duration::from_secs(3), brain.recv())
            .await
            .unwrap()
            .unwrap();
        match ev {
            BrainEventOut::ToolCall { id, name, args } => {
                assert_eq!(id, "fc-1");
                assert_eq!(name, "atspi_find");
                assert_eq!(args["query"], "Submit");
                saw_tool_call = true;
                brain
                    .send(BrainEventIn::ToolResult {
                        call_id: id,
                        name,
                        output: json!({ "elements": [] }),
                        is_error: false,
                    })
                    .await
                    .unwrap();
            }
            BrainEventOut::Interrupt => saw_interrupt = true,
            BrainEventOut::AudioOut(bytes) => {
                assert_eq!(bytes, b"\x01\x02\x03\x04");
                saw_audio = true;
            }
            BrainEventOut::Transcript {
                role,
                text,
                final_turn,
            } => {
                if role == "assistant" && text == "Done clicking." && final_turn {
                    saw_transcript = true;
                }
            }
            BrainEventOut::StatusNote(_) => {}
            BrainEventOut::Error(e) => panic!("unexpected gemini-live error: {e}"),
        }
        if saw_tool_call && saw_interrupt && saw_audio && saw_transcript {
            break;
        }
    }

    brain.close().await.unwrap();
    server_task.await.unwrap();

    assert!(saw_tool_call);
    assert!(saw_interrupt);
    assert!(saw_audio);
    assert!(saw_transcript);

    let setups = seen_setups.lock().await;
    assert_eq!(setups.len(), 2, "must transparently reconnect after goAway");
    assert_eq!(
        setups[0]["setup"]["generationConfig"]["mediaResolution"],
        "MEDIA_RESOLUTION_MEDIUM"
    );
    assert!(setups[0]["setup"]["contextWindowCompression"]["slidingWindow"].is_object());
    assert_eq!(
        setups[0]["setup"]["tools"][0]["functionDeclarations"][0]["behavior"],
        "NON_BLOCKING"
    );
    assert_eq!(
        setups[1]["setup"]["sessionResumption"]["handle"],
        "handle-abc-123"
    );

    let responses = seen_tool_responses.lock().await;
    assert_eq!(responses.len(), 1);
    assert_eq!(
        responses[0]["toolResponse"]["functionResponses"][0]["id"],
        "fc-1"
    );
}

#[tokio::test]
async fn openai_realtime_headers_session_tools_and_barge_in() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_headers: Arc<Mutex<(Option<String>, Option<String>)>> =
        Arc::new(Mutex::new((None, None)));
    let captured_messages: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));

    let hdrs_srv = captured_headers.clone();
    let msgs_srv = captured_messages.clone();

    let server_task = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let hdrs_cb = hdrs_srv.clone();
        let mut ws = accept_hdr_async(tcp, move |req: &Request, resp: Response| {
            let auth = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            let beta = req
                .headers()
                .get("openai-beta")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            if let Ok(mut guard) = hdrs_cb.try_lock() {
                *guard = (auth, beta);
            }
            Ok(resp)
        })
        .await
        .unwrap();

        // Receive session.update
        let first = ws.next().await.unwrap().unwrap();
        msgs_srv
            .lock()
            .await
            .push(serde_json::from_str(first.to_text().unwrap()).unwrap());

        ws.send(Message::Text(
            json!({ "type": "input_audio_buffer.speech_started" })
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        ws.send(Message::Text(
            json!({
                "type": "response.audio.delta",
                "delta": B64.encode(b"\x10\x20")
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        ws.send(Message::Text(
            json!({
                "type": "response.function_call_arguments.done",
                "call_id": "call-42",
                "name": "click",
                "arguments": "{\"x\":0.5,\"y\":0.5}"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();

        // Expect function_call_output + response.create from client
        for _ in 0..2 {
            if let Some(Ok(msg)) = ws.next().await
                && let Ok(txt) = msg.to_text()
            {
                msgs_srv
                    .lock()
                    .await
                    .push(serde_json::from_str(txt).unwrap());
            }
        }
    });

    let url = format!("ws://{addr}/v1/realtime");
    let mut brain =
        OpenAiRealtimeBrain::connect(test_brain_config(DriverKind::OpenAiRealtime, url))
            .await
            .unwrap();

    let mut saw_interrupt = false;
    let mut saw_audio = false;
    let mut saw_call = false;

    for _ in 0..6 {
        let ev = tokio::time::timeout(Duration::from_secs(3), brain.recv())
            .await
            .unwrap()
            .unwrap();
        match ev {
            BrainEventOut::Interrupt => saw_interrupt = true,
            BrainEventOut::AudioOut(pcm) => {
                assert_eq!(pcm, b"\x10\x20");
                saw_audio = true;
            }
            BrainEventOut::ToolCall { id, name, args } => {
                assert_eq!(id, "call-42");
                assert_eq!(name, "click");
                assert_eq!(args["x"], 0.5);
                saw_call = true;
                brain
                    .send(BrainEventIn::ToolResult {
                        call_id: id,
                        name,
                        output: json!({ "ok": true }),
                        is_error: false,
                    })
                    .await
                    .unwrap();
            }
            _ => {}
        }
        if saw_interrupt && saw_audio && saw_call {
            break;
        }
    }

    tokio::time::sleep(Duration::from_millis(80)).await;
    brain.close().await.unwrap();
    server_task.await.unwrap();

    let (auth, beta) = captured_headers.lock().await.clone();
    assert_eq!(auth.as_deref(), Some("Bearer test-secret-key"));
    assert_eq!(beta.as_deref(), Some("realtime=v1"));

    let msgs = captured_messages.lock().await;
    assert_eq!(msgs[0]["type"], "session.update");
    assert_eq!(msgs[0]["session"]["input_audio_format"], "pcm16");
    assert!(msgs.iter().any(|m| {
        m["type"] == "conversation.item.create" && m["item"]["type"] == "function_call_output"
    }));
    assert!(msgs.iter().any(|m| m["type"] == "response.create"));
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Value) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).await.unwrap();
        if n == 0 {
            panic!("unexpected EOF reading HTTP headers");
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }
    let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let content_len = headers
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let n = stream.read(&mut tmp).await.unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body: Value = serde_json::from_slice(&buf[header_end..header_end + content_len]).unwrap();
    (headers, body)
}

async fn write_http_json(stream: &mut tokio::net::TcpStream, body: &Value) {
    let bytes = serde_json::to_vec(body).unwrap();
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(resp.as_bytes()).await.unwrap();
    stream.write_all(&bytes).await.unwrap();
    stream.flush().await.unwrap();
}

#[tokio::test]
async fn modular_openai_compat_vision_and_tool_loop() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let bodies_srv = seen_bodies.clone();

    let server = tokio::spawn(async move {
        // Turn 1: return a tool_call
        let (mut s1, _) = listener.accept().await.unwrap();
        let (hdrs1, body1) = read_http_request(&mut s1).await;
        assert!(hdrs1.starts_with("POST /v1/chat/completions "));
        bodies_srv.lock().await.push(body1);
        write_http_json(
            &mut s1,
            &json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "tc-1",
                            "type": "function",
                            "function": {
                                "name": "atspi_find",
                                "arguments": "{\"query\":\"Save\"}"
                            }
                        }]
                    }
                }]
            }),
        )
        .await;

        // Turn 2: return final text after tool result
        let (mut s2, _) = listener.accept().await.unwrap();
        let (_, body2) = read_http_request(&mut s2).await;
        bodies_srv.lock().await.push(body2);
        write_http_json(
            &mut s2,
            &json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Found the Save button at (400, 300)."
                    }
                }]
            }),
        )
        .await;
    });

    let mut cfg = test_brain_config(DriverKind::Modular, format!("http://{addr}"));
    cfg.voice_enabled = false;
    cfg.modular_provider = ModularProvider::OpenAiCompat;

    let mut brain = ModularBrain::new(cfg).unwrap();
    brain
        .send(BrainEventIn::VideoFrame {
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            width: 640,
            height: 480,
        })
        .await
        .unwrap();
    brain
        .send(BrainEventIn::UserText("Locate Save".into()))
        .await
        .unwrap();

    let ev1 = tokio::time::timeout(Duration::from_secs(3), brain.recv())
        .await
        .unwrap()
        .unwrap();
    match ev1 {
        BrainEventOut::ToolCall { id, name, args } => {
            assert_eq!(id, "tc-1");
            assert_eq!(name, "atspi_find");
            assert_eq!(args["query"], "Save");
            brain
                .send(BrainEventIn::ToolResult {
                    call_id: id,
                    name,
                    output: json!({ "center": [400, 300] }),
                    is_error: false,
                })
                .await
                .unwrap();
        }
        other => panic!("expected ToolCall, got {other:?}"),
    }

    let ev2 = tokio::time::timeout(Duration::from_secs(3), brain.recv())
        .await
        .unwrap()
        .unwrap();
    match ev2 {
        BrainEventOut::Transcript {
            role,
            text,
            final_turn,
        } => {
            assert_eq!(role, "assistant");
            assert!(text.contains("Save button"));
            assert!(final_turn);
        }
        other => panic!("expected Transcript, got {other:?}"),
    }

    brain.close().await.unwrap();
    server.await.unwrap();

    let bodies = seen_bodies.lock().await;
    assert_eq!(bodies.len(), 2);
    // Verify image_url base64 was embedded in the first request.
    let serialized = bodies[0].to_string();
    assert!(serialized.contains("data:image/jpeg;base64,"));
}

#[tokio::test]
async fn modular_anthropic_vision_and_tool_loop() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let (mut s1, _) = listener.accept().await.unwrap();
        let (hdrs1, body1) = read_http_request(&mut s1).await;
        assert!(hdrs1.starts_with("POST /v1/messages "));
        assert!(
            hdrs1
                .to_ascii_lowercase()
                .contains("x-api-key: test-secret-key")
        );
        assert!(body1.to_string().contains("\"media_type\":\"image/jpeg\""));
        write_http_json(
            &mut s1,
            &json!({
                "content": [{
                    "type": "tool_use",
                    "id": "tu-9",
                    "name": "annotate",
                    "input": { "items": [] }
                }]
            }),
        )
        .await;

        let (mut s2, _) = listener.accept().await.unwrap();
        let (_, body2) = read_http_request(&mut s2).await;
        assert!(body2.to_string().contains("\"tool_result\""));
        write_http_json(
            &mut s2,
            &json!({
                "content": [{
                    "type": "text",
                    "text": "Annotation updated."
                }]
            }),
        )
        .await;
    });

    let mut cfg = test_brain_config(DriverKind::Modular, format!("http://{addr}"));
    cfg.voice_enabled = false;
    cfg.modular_provider = ModularProvider::Anthropic;

    let mut brain = ModularBrain::new(cfg).unwrap();
    brain
        .send(BrainEventIn::VideoFrame {
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            width: 320,
            height: 240,
        })
        .await
        .unwrap();
    brain
        .send(BrainEventIn::UserText("Highlight target".into()))
        .await
        .unwrap();

    let ev1 = tokio::time::timeout(Duration::from_secs(3), brain.recv())
        .await
        .unwrap()
        .unwrap();
    match ev1 {
        BrainEventOut::ToolCall { id, name, .. } => {
            assert_eq!(id, "tu-9");
            assert_eq!(name, "annotate");
            brain
                .send(BrainEventIn::ToolResult {
                    call_id: id,
                    name,
                    output: json!({ "ok": true }),
                    is_error: false,
                })
                .await
                .unwrap();
        }
        other => panic!("expected ToolCall, got {other:?}"),
    }

    let ev2 = tokio::time::timeout(Duration::from_secs(3), brain.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        ev2,
        BrainEventOut::Transcript {
            role: "assistant".into(),
            text: "Annotation updated.".into(),
            final_turn: true
        }
    );

    brain.close().await.unwrap();
    server.await.unwrap();
}

#[tokio::test]
async fn mcp_stdio_jsonrpc_safety_gates_and_no_bypass() {
    let cfg = Config {
        mode: SafetyMode::Guide,
        wayland_display: Some("/nonexistent/wayland".into()),
        sway_sock: Some("/nonexistent/sway.sock".into()),
        ..Default::default()
    };

    let mut server = McpServer::from_runtime(DesktopRuntime::init(cfg));

    // initialize
    let init = server
        .handle_request(json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }))
        .await
        .unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "parasail");

    // notification returns None
    assert!(
        server
            .handle_request(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
            .await
            .is_none()
    );

    // tools/list returns all 6 parasail_* tools
    let list = server
        .handle_request(json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
        .await
        .unwrap();
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec![
            "parasail_state",
            "parasail_capture",
            "parasail_atspi_find",
            "parasail_action",
            "parasail_annotate",
            "parasail_task"
        ]
    );

    // Guide mode MUST block parasail_action click
    let blocked = server
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "parasail_action",
                "arguments": { "action": "click", "x": 0.5, "y": 0.5 }
            }
        }))
        .await
        .unwrap();
    assert_eq!(blocked["result"]["isError"], true);
    assert!(
        blocked["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("guide mode")
    );

    // Drive mode: destructive command enters Reviewing and CANNOT be confirmed via MCP
    server.runtime.safety.set_mode(SafetyMode::Drive);
    let danger = server
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "parasail_action",
                "arguments": { "action": "type_text", "text": "rm -rf /tmp/foo" }
            }
        }))
        .await
        .unwrap();
    assert_eq!(danger["result"]["isError"], true);
    assert!(
        danger["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("local HUD confirmation")
    );
    assert!(matches!(
        server.runtime.safety.state,
        SafetyState::Reviewing(_)
    ));

    // Annotations succeed in read-only mode
    let ann = server
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "parasail_annotate",
                "arguments": {
                    "items": [{
                        "id": "a1",
                        "kind": "circle",
                        "x": 0.45,
                        "y": 0.32,
                        "label": "Click here",
                        "color": "#5B9BD5"
                    }]
                }
            }
        }))
        .await
        .unwrap();
    assert_eq!(ann["result"]["isError"], false);
}

#[tokio::test]
async fn mcp_parasail_task_runs_bounded_modular_loop() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_task = tokio::spawn(async move {
        // Step 1: ask to annotate
        let (mut s1, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s1).await;
        write_http_json(
            &mut s1,
            &json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "step-1",
                            "type": "function",
                            "function": {
                                "name": "annotate",
                                "arguments": "{\"items\":[{\"id\":\"p1\",\"kind\":\"label\",\"x\":0.2,\"y\":0.3,\"label\":\"Here\"}]}"
                            }
                        }]
                    }
                }]
            }),
        )
        .await;

        // Step 2: finish with summary
        let (mut s2, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s2).await;
        write_http_json(
            &mut s2,
            &json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Annotated target cleanly."
                    }
                }]
            }),
        )
        .await;
    });

    let cfg = Config {
        mode: SafetyMode::Guide,
        driver: DriverKind::Modular,
        modular_provider: ModularProvider::OpenAiCompat,
        endpoint: Some(format!("http://{addr}")),
        wayland_display: Some("/nonexistent/wayland".into()),
        sway_sock: Some("/nonexistent/sway.sock".into()),
        ..Default::default()
    };

    let mut mcp = McpServer::from_runtime(DesktopRuntime::init(cfg));
    let resp = mcp
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "parasail_task",
                "arguments": { "prompt": "Mark the target", "max_steps": 4 }
            }
        }))
        .await
        .unwrap();
    assert_eq!(resp["result"]["isError"], false);
    let report: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(report["driver"], "modular");
    assert_eq!(report["steps"].as_array().unwrap().len(), 1);
    assert_eq!(report["steps"][0]["tool"], "annotate");
    assert!(
        report["final_summary"]
            .as_str()
            .unwrap()
            .contains("Annotated target cleanly.")
    );
    server_task.await.unwrap();
}

#[tokio::test]
async fn compound_burst_tools_enforce_safety_and_expose_schemas() {
    use parasail::brain::tools::default_tools;
    use parasail::mcp::mcp_tool_definitions;
    use parasail::session::{adaptive_frame_interval, is_mutating_tool};

    // Schemas expose all three compound speed tools.
    let tool_names: Vec<String> = default_tools().into_iter().map(|t| t.name).collect();
    for expected in ["click_and_type", "click_element", "batch"] {
        assert!(
            tool_names.iter().any(|n| n == expected),
            "default_tools missing {expected}"
        );
        assert!(is_mutating_tool(expected));
    }
    assert!(!is_mutating_tool("atspi_find"));
    assert!(!is_mutating_tool("zoom_region"));

    let mcp_defs = mcp_tool_definitions();
    let action_enum = mcp_defs
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "parasail_action")
        .unwrap()["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap();
    for expected in ["click_and_type", "click_element", "batch"] {
        assert!(
            action_enum.iter().any(|v| v == expected),
            "parasail_action enum missing {expected}"
        );
    }

    // Adaptive cadence bursts fast after activity and backs off when idle.
    assert_eq!(
        adaptive_frame_interval(1000, true),
        Duration::from_millis(250)
    );
    assert_eq!(
        adaptive_frame_interval(1000, false),
        Duration::from_millis(1000)
    );
    assert_eq!(
        adaptive_frame_interval(150, true),
        Duration::from_millis(200)
    );

    // Guide mode strictly blocks all compound tools.
    let guide_cfg = Config {
        mode: SafetyMode::Guide,
        wayland_display: Some("/nonexistent/wayland".into()),
        sway_sock: Some("/nonexistent/sway.sock".into()),
        ..Default::default()
    };
    let mut guide_mcp = McpServer::from_runtime(DesktopRuntime::init(guide_cfg));
    for payload in [
        json!({ "action": "click_and_type", "x": 0.5, "y": 0.5, "text": "hello" }),
        json!({ "action": "click_element", "query": "Search" }),
        json!({ "action": "batch", "steps": [{ "action": "type_text", "text": "hi" }] }),
    ] {
        let resp = guide_mcp
            .handle_request(json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": { "name": "parasail_action", "arguments": payload }
            }))
            .await
            .unwrap();
        assert_eq!(resp["result"]["isError"], true);
        assert!(
            resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("read-only")
        );
    }

    // Drive mode pre-validates EVERY step of a batch before running step 1:
    // a destructive step #2 must block the whole batch for local HUD confirmation
    // even when step #1 is a harmless click (no Wayland input attempted!).
    let drive_cfg = Config {
        mode: SafetyMode::Drive,
        wayland_display: Some("/nonexistent/wayland".into()),
        sway_sock: Some("/nonexistent/sway.sock".into()),
        ..Default::default()
    };
    let mut drive_mcp = McpServer::from_runtime(DesktopRuntime::init(drive_cfg));
    let blocked = drive_mcp
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "parasail_action",
                "arguments": {
                    "action": "batch",
                    "steps": [
                        { "action": "click", "x": 0.5, "y": 0.5 },
                        { "action": "type_text", "text": "rm -rf /tmp/boom" }
                    ]
                }
            }
        }))
        .await
        .unwrap();
    assert_eq!(blocked["result"]["isError"], true);
    assert!(
        blocked["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("local HUD confirmation")
    );
    assert!(matches!(
        drive_mcp.runtime.safety.state,
        SafetyState::Reviewing(_)
    ));

    // Invalid batch boundaries (empty or >12 steps) fail cleanly.
    let drive_cfg2 = Config {
        mode: SafetyMode::Autonomous,
        wayland_display: Some("/nonexistent/wayland".into()),
        sway_sock: Some("/nonexistent/sway.sock".into()),
        ..Default::default()
    };
    let mut auto_mcp = McpServer::from_runtime(DesktopRuntime::init(drive_cfg2));
    let empty_resp = auto_mcp
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": { "name": "parasail_action", "arguments": { "action": "batch", "steps": [] } }
        }))
        .await
        .unwrap();
    assert_eq!(empty_resp["result"]["isError"], true);

    let too_many: Vec<Value> = (0..13)
        .map(|_| json!({ "action": "wait_ms", "ms": 1 }))
        .collect();
    let over_resp = auto_mcp
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": { "name": "parasail_action", "arguments": { "action": "batch", "steps": too_many } }
        }))
        .await
        .unwrap();
    assert_eq!(over_resp["result"]["isError"], true);

    // Wait-only batch executes cleanly without touching Wayland.
    let wait_resp = auto_mcp
        .handle_request(json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "parasail_action",
                "arguments": { "action": "batch", "steps": [{ "action": "wait_ms", "ms": 5 }] }
            }
        }))
        .await
        .unwrap();
    assert_eq!(wait_resp["result"]["isError"], false);
}
