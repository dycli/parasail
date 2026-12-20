//! Uniform tool declarations shared across all `LiveBrain` drivers, with
//! schema adapters for Gemini Live (`NON_BLOCKING`), OpenAI Realtime,
//! OpenAI Chat Completions, and Anthropic Messages.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDeclaration {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Returns the canonical `parasail` desktop + annotation + delegation tools.
pub fn default_tools() -> Vec<ToolDeclaration> {
    vec![
        ToolDeclaration {
            name: "click".into(),
            description: "Left-click at normalized (0.0..1.0) or pixel coordinates on the active output.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number", "description": "Horizontal coordinate (0.0..1.0 normalized or pixel)" },
                    "y": { "type": "number", "description": "Vertical coordinate (0.0..1.0 normalized or pixel)" },
                    "normalized": { "type": "boolean", "description": "Set true for 0..1 normalized coords, false for raw pixels" },
                    "context": { "type": "string", "description": "Short label of the UI control being clicked" }
                },
                "required": ["x", "y"]
            }),
        },
        ToolDeclaration {
            name: "double_click".into(),
            description: "Double-click at normalized (0.0..1.0) or pixel coordinates.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "normalized": { "type": "boolean" },
                    "context": { "type": "string" }
                },
                "required": ["x", "y"]
            }),
        },
        ToolDeclaration {
            name: "right_click".into(),
            description: "Right-click at normalized (0.0..1.0) or pixel coordinates.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "normalized": { "type": "boolean" },
                    "context": { "type": "string" }
                },
                "required": ["x", "y"]
            }),
        },
        ToolDeclaration {
            name: "drag".into(),
            description: "Press left button at (x1, y1), drag smoothly to (x2, y2), and release.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x1": { "type": "number" },
                    "y1": { "type": "number" },
                    "x2": { "type": "number" },
                    "y2": { "type": "number" },
                    "normalized": { "type": "boolean" }
                },
                "required": ["x1", "y1", "x2", "y2"]
            }),
        },
        ToolDeclaration {
            name: "scroll".into(),
            description: "Scroll wheel at optional (x, y) by discrete steps (positive delta_y scrolls down).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "normalized": { "type": "boolean" },
                    "delta_x": { "type": "integer", "description": "Horizontal scroll steps" },
                    "delta_y": { "type": "integer", "description": "Vertical scroll steps (positive = down)" }
                },
                "required": ["delta_y"]
            }),
        },
        ToolDeclaration {
            name: "type_text".into(),
            description: "Type text into the currently focused window.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Literal text to type" }
                },
                "required": ["text"]
            }),
        },
        ToolDeclaration {
            name: "hotkey".into(),
            description: "Press a key or modifier chord such as 'ctrl+c', 'alt+tab', 'Return', 'Escape', or 'F5'.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "chord": { "type": "string" }
                },
                "required": ["chord"]
            }),
        },
        ToolDeclaration {
            name: "focus_window".into(),
            description: "Focus a window by compositor ID, app_id, or title substring.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" }
                },
                "required": ["query"]
            }),
        },
        ToolDeclaration {
            name: "zoom_region".into(),
            description: "Capture a high-resolution zoomed crop around a target region (normalized 0..1 or pixel coords) for precise targeting.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "w": { "type": "number" },
                    "h": { "type": "number" },
                    "normalized": { "type": "boolean" }
                },
                "required": ["x", "y", "w", "h"]
            }),
        },
        ToolDeclaration {
            name: "atspi_find".into(),
            description: "Query AT-SPI2 accessibility tree for matching UI elements, bounds, and center coordinates.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "role": { "type": "string" },
                    "max_results": { "type": "integer" }
                }
            }),
        },
        ToolDeclaration {
            name: "annotate".into(),
            description: "Draw visual guide annotations (circle, box, arrow, label) on the local HUD overlay.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "kind": { "type": "string", "enum": ["circle", "box", "arrow", "label"] },
                                "x": { "type": "number" },
                                "y": { "type": "number" },
                                "w": { "type": "number" },
                                "h": { "type": "number" },
                                "x2": { "type": "number" },
                                "y2": { "type": "number" },
                                "label": { "type": "string" },
                                "color": { "type": "string" }
                            },
                            "required": ["id", "kind", "x", "y"]
                        }
                    }
                },
                "required": ["items"]
            }),
        },
        ToolDeclaration {
            name: "clear_annotations".into(),
            description: "Clear all active annotations from the local HUD overlay.".into(),
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        },
        ToolDeclaration {
            name: "click_and_type".into(),
            description: "Click at (x, y), optionally clear the field (ctrl+a), type text, and optionally press Return — all in one fast round-trip.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number", "description": "Horizontal coordinate (0.0..1.0 normalized or pixel)" },
                    "y": { "type": "number", "description": "Vertical coordinate (0.0..1.0 normalized or pixel)" },
                    "normalized": { "type": "boolean" },
                    "text": { "type": "string", "description": "Text to type after clicking" },
                    "clear_first": { "type": "boolean", "description": "Send ctrl+a before typing to replace existing text" },
                    "press_enter": { "type": "boolean", "description": "Press Return after typing" },
                    "context": { "type": "string", "description": "Short label of the UI control" }
                },
                "required": ["x", "y", "text"]
            }),
        },
        ToolDeclaration {
            name: "click_element".into(),
            description: "Find the first visible AT-SPI2 UI element matching query/role and click its center immediately (optionally typing text and pressing Return) in one turn.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Substring to match against element name or text" },
                    "role": { "type": "string", "description": "Optional AT-SPI2 role filter (e.g. button, entry, link)" },
                    "text": { "type": "string", "description": "Optional text to type after clicking the element" },
                    "clear_first": { "type": "boolean", "description": "Send ctrl+a before typing" },
                    "press_enter": { "type": "boolean", "description": "Press Return after typing" }
                }
            }),
        },
        ToolDeclaration {
            name: "batch".into(),
            description: "Execute up to 12 desktop UI steps (click, double_click, right_click, drag, scroll, type_text, hotkey, focus_window, wait_ms) locally in a single fast turn.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of action objects, each with an 'action' field and its parameters.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": ["click", "double_click", "right_click", "drag", "scroll", "type_text", "hotkey", "focus_window", "wait_ms"]
                                },
                                "x": { "type": "number" },
                                "y": { "type": "number" },
                                "x1": { "type": "number" },
                                "y1": { "type": "number" },
                                "x2": { "type": "number" },
                                "y2": { "type": "number" },
                                "normalized": { "type": "boolean" },
                                "delta_x": { "type": "integer" },
                                "delta_y": { "type": "integer" },
                                "text": { "type": "string" },
                                "chord": { "type": "string" },
                                "query": { "type": "string" },
                                "context": { "type": "string" },
                                "ms": { "type": "integer", "description": "Delay in milliseconds (max 1000) for wait_ms" }
                            },
                            "required": ["action"]
                        }
                    }
                },
                "required": ["steps"]
            }),
        },
        ToolDeclaration {
            name: "ask_bridge".into(),
            description: "Delegate a complex coding, research, or background request to Bridge (Libri gateway).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "Task or question for Bridge" }
                },
                "required": ["prompt"]
            }),
        },
    ]
}

pub fn to_gemini_tools(tools: &[ToolDeclaration]) -> Value {
    let decls: Vec<Value> = tools
        .iter()
        .map(|t| {
            let empty_object = t
                .parameters
                .get("properties")
                .and_then(Value::as_object)
                .is_some_and(|p| p.is_empty());
            if empty_object {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "behavior": "NON_BLOCKING"
                })
            } else {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "behavior": "NON_BLOCKING",
                    "parameters": t.parameters
                })
            }
        })
        .collect();
    json!([{ "functionDeclarations": decls }])
}

pub fn to_openai_realtime_tools(tools: &[ToolDeclaration]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                })
            })
            .collect(),
    )
}

pub fn to_openai_chat_tools(tools: &[ToolDeclaration]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    }
                })
            })
            .collect(),
    )
}

pub fn to_anthropic_tools(tools: &[ToolDeclaration]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters
                })
            })
            .collect(),
    )
}
