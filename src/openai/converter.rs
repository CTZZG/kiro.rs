//! OpenAI Chat Completions -> Anthropic Messages 转换

use std::collections::HashMap;

use serde_json::json;

use crate::anthropic::types::{
    Message as AnthropicMessage, MessagesRequest, Metadata, SystemMessage, Tool as AnthropicTool,
};

use super::types::{
    ChatCompletionsRequest, ChatMessage, ChatToolDefinition, ContentPart, ImageUrlField,
    MessageContent, ResponseContentPart, ResponseInput, ResponseInputItem, ResponseItemContent,
    ResponseOutputContent, ResponseToolDefinition, ResponsesRequest,
};

/// OpenAI 转换错误
#[derive(Debug)]
pub enum ConversionError {
    EmptyMessages,
    UnsupportedRole(String),
    UnsupportedContentPart(String),
    UnsupportedImageUrl(String),
    UnsupportedToolType(String),
    MissingToolCallId,
    InvalidToolArguments(String),
}

impl std::fmt::Display for ConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyMessages => write!(f, "messages 不能为空"),
            Self::UnsupportedRole(role) => write!(f, "不支持的消息角色: {}", role),
            Self::UnsupportedContentPart(part) => write!(f, "不支持的内容块类型: {}", part),
            Self::UnsupportedImageUrl(url) => {
                write!(f, "仅支持 data URL 格式图片，收到: {}", url)
            }
            Self::UnsupportedToolType(tool_type) => {
                write!(f, "仅支持 function 工具，收到: {}", tool_type)
            }
            Self::MissingToolCallId => write!(f, "tool 消息缺少 tool_call_id"),
            Self::InvalidToolArguments(msg) => write!(f, "工具参数不是合法 JSON: {}", msg),
        }
    }
}

impl std::error::Error for ConversionError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseToolKind {
    Function,
    Custom,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponseToolRoute {
    pub name: String,
    pub namespace: Option<String>,
    pub kind: ResponseToolKind,
}

#[derive(Debug)]
pub struct ResponsesConversionResult {
    pub request: MessagesRequest,
    pub tool_routes: HashMap<String, ResponseToolRoute>,
}

/// 转换 OpenAI Chat Completions 请求
pub fn convert_chat_request(
    req: &ChatCompletionsRequest,
) -> Result<MessagesRequest, ConversionError> {
    if req.messages.is_empty() {
        return Err(ConversionError::EmptyMessages);
    }

    let mut system_messages = Vec::new();
    let mut messages = Vec::new();

    for message in &req.messages {
        match message.role.as_str() {
            "system" | "developer" => {
                let text = flatten_text_content(message.content.as_ref())?;
                if !text.is_empty() {
                    system_messages.push(SystemMessage { text });
                }
            }
            "user" => messages.push(AnthropicMessage {
                role: "user".to_string(),
                content: convert_user_content(message.content.as_ref())?,
            }),
            "assistant" => messages.push(AnthropicMessage {
                role: "assistant".to_string(),
                content: convert_assistant_content(message)?,
            }),
            "tool" => messages.push(AnthropicMessage {
                role: "user".to_string(),
                content: convert_tool_content(message)?,
            }),
            other => return Err(ConversionError::UnsupportedRole(other.to_string())),
        }
    }

    Ok(MessagesRequest {
        model: req.model.clone(),
        max_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(4096),
        messages,
        stream: req.stream,
        system: (!system_messages.is_empty()).then_some(system_messages),
        tools: convert_chat_tools(req.tools.as_ref())?,
        tool_choice: req.tool_choice.clone(),
        thinking: None,
        output_config: None,
        metadata: req.user.as_ref().map(|user| Metadata {
            user_id: Some(user.clone()),
        }),
    })
}

/// 转换 Responses 请求
#[cfg(test)]
pub fn convert_responses_request(
    req: &ResponsesRequest,
) -> Result<MessagesRequest, ConversionError> {
    Ok(convert_responses_request_with_routes(req)?.request)
}

pub fn convert_responses_request_with_routes(
    req: &ResponsesRequest,
) -> Result<ResponsesConversionResult, ConversionError> {
    let mut system_messages = Vec::new();
    if let Some(instructions) = &req.instructions {
        if !instructions.is_empty() {
            system_messages.push(SystemMessage {
                text: instructions.clone(),
            });
        }
    }

    let messages = match req.input.as_ref() {
        Some(ResponseInput::Text(text)) => vec![AnthropicMessage {
            role: "user".to_string(),
            content: json!(text),
        }],
        Some(ResponseInput::Items(items)) => convert_responses_items(items, &mut system_messages)?,
        Some(ResponseInput::Item(item)) => {
            convert_responses_items(std::slice::from_ref(item), &mut system_messages)?
        }
        None => Vec::new(),
    };

    if messages.is_empty() {
        return Err(ConversionError::EmptyMessages);
    }

    let mut tool_definitions = req.tools.clone().unwrap_or_default();
    if let Some(input) = req.input.as_ref() {
        let items: &[ResponseInputItem] = match input {
            ResponseInput::Items(items) => items,
            ResponseInput::Item(item) => std::slice::from_ref(item),
            ResponseInput::Text(_) => &[],
        };
        for item in items {
            if matches!(
                item.item_type.as_deref(),
                Some("additional_tools") | Some("tool_search_output")
            ) {
                tool_definitions.extend(item.tools.clone().unwrap_or_default());
            }
        }
    }
    let (tools, tool_routes) = convert_response_tools(&tool_definitions)?;

    Ok(ResponsesConversionResult {
        request: MessagesRequest {
            model: req.model.clone(),
            max_tokens: req.max_output_tokens.unwrap_or(4096),
            messages,
            stream: req.stream,
            system: (!system_messages.is_empty()).then_some(system_messages),
            tools,
            tool_choice: req.tool_choice.clone(),
            thinking: None,
            output_config: None,
            metadata: req.user.as_ref().map(|user| Metadata {
                user_id: Some(user.clone()),
            }),
        },
        tool_routes,
    })
}

fn flatten_text_content(content: Option<&MessageContent>) -> Result<String, ConversionError> {
    let Some(content) = content else {
        return Ok(String::new());
    };

    match content {
        MessageContent::Text(text) => Ok(text.clone()),
        MessageContent::Parts(parts) => {
            let mut text_parts = Vec::new();
            for part in parts {
                match part.part_type.as_str() {
                    "text" => {
                        if let Some(text) = &part.text {
                            text_parts.push(text.clone());
                        }
                    }
                    other => {
                        return Err(ConversionError::UnsupportedContentPart(other.to_string()));
                    }
                }
            }
            Ok(text_parts.join("\n"))
        }
    }
}

fn convert_user_content(
    content: Option<&MessageContent>,
) -> Result<serde_json::Value, ConversionError> {
    let Some(content) = content else {
        return Ok(json!(""));
    };

    match content {
        MessageContent::Text(text) => Ok(json!(text)),
        MessageContent::Parts(parts) => {
            let mut blocks = Vec::new();
            for part in parts {
                blocks.push(convert_content_part(part)?);
            }
            Ok(json!(blocks))
        }
    }
}

fn convert_assistant_content(message: &ChatMessage) -> Result<serde_json::Value, ConversionError> {
    let mut blocks = Vec::new();

    if let Some(content) = message.content.as_ref() {
        match content {
            MessageContent::Text(text) => {
                if !text.is_empty() {
                    blocks.push(json!({
                        "type": "text",
                        "text": text
                    }));
                }
            }
            MessageContent::Parts(parts) => {
                for part in parts {
                    match part.part_type.as_str() {
                        "text" => {
                            if let Some(text) = &part.text {
                                blocks.push(json!({
                                    "type": "text",
                                    "text": text
                                }));
                            }
                        }
                        other => {
                            return Err(ConversionError::UnsupportedContentPart(other.to_string()));
                        }
                    }
                }
            }
        }
    }

    if let Some(tool_calls) = &message.tool_calls {
        for tool_call in tool_calls {
            let input = parse_tool_arguments(&tool_call.function.arguments)?;
            blocks.push(json!({
                "type": "tool_use",
                "id": tool_call.id,
                "name": tool_call.function.name,
                "input": input
            }));
        }
    }

    if blocks.is_empty() {
        Ok(json!(""))
    } else if blocks.len() == 1
        && message.tool_calls.is_none()
        && blocks[0].get("type").and_then(|v| v.as_str()) == Some("text")
    {
        Ok(blocks[0]["text"].clone())
    } else {
        Ok(json!(blocks))
    }
}

fn convert_tool_content(message: &ChatMessage) -> Result<serde_json::Value, ConversionError> {
    let tool_call_id = message
        .tool_call_id
        .as_ref()
        .ok_or(ConversionError::MissingToolCallId)?;
    let content = convert_tool_result_content(message.content.as_ref())?;

    Ok(json!([
        {
            "type": "tool_result",
            "tool_use_id": tool_call_id,
            "content": content,
            "is_error": false
        }
    ]))
}

fn convert_tool_result_content(
    content: Option<&MessageContent>,
) -> Result<serde_json::Value, ConversionError> {
    let Some(content) = content else {
        return Ok(json!(""));
    };

    match content {
        MessageContent::Text(text) => Ok(json!(text)),
        MessageContent::Parts(parts) => {
            let mut blocks = Vec::new();
            for part in parts {
                match part.part_type.as_str() {
                    "text" => {
                        if let Some(text) = &part.text {
                            blocks.push(json!({
                                "type": "text",
                                "text": text
                            }));
                        }
                    }
                    other => {
                        return Err(ConversionError::UnsupportedContentPart(other.to_string()));
                    }
                }
            }
            Ok(json!(blocks))
        }
    }
}

fn convert_content_part(part: &ContentPart) -> Result<serde_json::Value, ConversionError> {
    match part.part_type.as_str() {
        "text" => Ok(json!({
            "type": "text",
            "text": part.text.clone().unwrap_or_default()
        })),
        "image_url" => convert_image_part(part.image_url.as_ref()),
        other => Err(ConversionError::UnsupportedContentPart(other.to_string())),
    }
}

fn convert_responses_items(
    items: &[ResponseInputItem],
    system_messages: &mut Vec<SystemMessage>,
) -> Result<Vec<AnthropicMessage>, ConversionError> {
    let mut messages = Vec::new();

    for item in items {
        match item.item_type.as_deref() {
            Some("function_call_output")
            | Some("custom_tool_call_output")
            | Some("mcp_tool_call_output") => {
                if item.call_id.is_some() {
                    messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: convert_function_call_output(item)?,
                    });
                } else {
                    tracing::debug!(
                        item_type = ?item.item_type,
                        "Skipping unpaired Responses tool output without call_id"
                    );
                }
            }
            Some("function_call") => {
                if item.call_id.is_some() && item.name.is_some() {
                    messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content: convert_function_call_item(item)?,
                    });
                } else {
                    tracing::debug!("Skipping malformed Responses function_call item");
                }
            }
            Some("custom_tool_call") => {
                if item.call_id.is_some() && item.name.is_some() {
                    messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content: convert_custom_tool_call_item(item)?,
                    });
                } else {
                    tracing::debug!("Skipping malformed Responses custom_tool_call item");
                }
            }
            Some("tool_search_call") => {
                if let Some(content) = convert_generic_response_call_item(item, "tool_search")? {
                    messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content,
                    });
                }
            }
            Some("tool_search_output") => {
                if let Some(content) = convert_tool_search_output(item)? {
                    messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content,
                    });
                }
            }
            Some("agent_message") => {
                if let Some(message) = convert_agent_message(item)? {
                    messages.push(message);
                }
            }
            Some(item_type) if is_generic_response_call(item_type) => {
                if let Some(content) = convert_generic_response_call_item(item, item_type)? {
                    messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content,
                    });
                }
            }
            Some(item_type) if is_generic_response_call_output(item_type) => {
                if item.call_id.is_some() {
                    messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: convert_function_call_output(item)?,
                    });
                }
            }
            Some("additional_tools")
            | Some("reasoning")
            | Some("compaction")
            | Some("compaction_summary")
            | Some("compaction_trigger")
            | Some("context_compaction") => {}
            Some("message") | None => {
                let Some(role) = item.role.as_deref() else {
                    tracing::debug!("Skipping Responses item without a role");
                    continue;
                };

                match role {
                    "system" | "developer" => {
                        let text = flatten_response_text(item.content.as_ref())?;
                        if !text.is_empty() {
                            system_messages.push(SystemMessage { text });
                        }
                    }
                    "user" => messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: convert_response_message_content(item.content.as_ref())?,
                    }),
                    "assistant" => messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content: convert_response_assistant_content(item)?,
                    }),
                    other => return Err(ConversionError::UnsupportedRole(other.to_string())),
                }
            }
            Some(other) => {
                // Responses gains new server-side/metadata item variants regularly. If an item
                // is not model input, dropping it is safer than rejecting the entire Codex turn.
                tracing::debug!(
                    item_type = other,
                    "Skipping non-message Responses input item"
                );
            }
        }
    }

    Ok(messages)
}

fn is_generic_response_call(item_type: &str) -> bool {
    matches!(
        item_type,
        "local_shell_call"
            | "shell_call"
            | "apply_patch_call"
            | "computer_call"
            | "mcp_call"
            | "code_interpreter_call"
    )
}

fn is_generic_response_call_output(item_type: &str) -> bool {
    matches!(
        item_type,
        "local_shell_call_output"
            | "shell_call_output"
            | "apply_patch_call_output"
            | "computer_call_output"
            | "mcp_call_output"
            | "code_interpreter_call_output"
    )
}

fn convert_response_message_content(
    content: Option<&ResponseItemContent>,
) -> Result<serde_json::Value, ConversionError> {
    let Some(content) = content else {
        return Ok(json!(""));
    };

    match content {
        ResponseItemContent::Text(text) => Ok(json!(text)),
        ResponseItemContent::Parts(parts) => {
            let mut blocks = Vec::new();
            for part in parts {
                blocks.push(convert_response_content_part(part)?);
            }
            Ok(json!(blocks))
        }
        ResponseItemContent::Json(value) => convert_raw_response_message_content(value),
    }
}

fn convert_response_assistant_content(
    item: &ResponseInputItem,
) -> Result<serde_json::Value, ConversionError> {
    let Some(content) = item.content.as_ref() else {
        return Ok(json!(""));
    };

    match content {
        ResponseItemContent::Text(text) => Ok(json!(text)),
        ResponseItemContent::Parts(parts) => {
            let mut blocks = Vec::new();
            for part in parts {
                match part.part_type.as_str() {
                    "text" | "input_text" | "output_text" => {
                        if let Some(text) = &part.text {
                            blocks.push(response_text_block(text));
                        }
                    }
                    "refusal" => {
                        if let Some(text) = part.refusal.as_ref().or(part.text.as_ref()) {
                            blocks.push(response_text_block(text));
                        }
                    }
                    "input_image" | "image_url" | "image" | "input_audio" | "audio"
                    | "input_file" | "file" => {
                        tracing::debug!(
                            part_type = %part.part_type,
                            "Skipping non-text assistant Responses content part"
                        );
                    }
                    "encrypted_content" => {
                        tracing::debug!(
                            has_content = part.encrypted_content.is_some(),
                            "Skipping encrypted assistant Responses content part"
                        );
                    }
                    "" => {
                        if let Some(text) = &part.text {
                            blocks.push(response_text_block(text));
                        }
                    }
                    other => {
                        tracing::debug!(
                            part_type = other,
                            "Skipping unknown assistant Responses content part"
                        );
                    }
                }
            }
            Ok(json!(blocks))
        }
        ResponseItemContent::Json(value) => {
            let mut blocks = Vec::new();
            collect_raw_assistant_blocks(value, &mut blocks);
            Ok(json!(blocks))
        }
    }
}

fn convert_agent_message(
    item: &ResponseInputItem,
) -> Result<Option<AnthropicMessage>, ConversionError> {
    let text = flatten_response_text(item.content.as_ref())?;
    if text.is_empty() {
        return Ok(None);
    }

    let author = item
        .extra
        .get("author")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("agent");
    let recipient = item
        .extra
        .get("recipient")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("assistant");

    Ok(Some(AnthropicMessage {
        role: "user".to_string(),
        content: json!(format!("[Agent message {author} -> {recipient}]\n{text}")),
    }))
}

fn convert_generic_response_call_item(
    item: &ResponseInputItem,
    default_name: &str,
) -> Result<Option<serde_json::Value>, ConversionError> {
    let Some(call_id) = item.call_id.as_ref() else {
        tracing::debug!(
            item_type = ?item.item_type,
            "Skipping Responses call without call_id"
        );
        return Ok(None);
    };

    let name = item.name.as_deref().unwrap_or(default_name);
    let input = if let Some(arguments) = item.arguments.as_deref() {
        match parse_tool_arguments(arguments) {
            Ok(value) => value,
            Err(error) => {
                tracing::debug!(%error, "Treating non-JSON generic Responses call arguments as text");
                json!({"input": arguments})
            }
        }
    } else if let Some(value) = ["action", "operation", "input"]
        .into_iter()
        .find_map(|key| item.extra.get(key))
    {
        match value {
            serde_json::Value::Object(_) => value.clone(),
            serde_json::Value::String(text) => json!({"input": text}),
            other => json!({"value": other}),
        }
    } else {
        json!({})
    };

    Ok(Some(json!([
        {
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": input
        }
    ])))
}

fn convert_tool_search_output(
    item: &ResponseInputItem,
) -> Result<Option<serde_json::Value>, ConversionError> {
    let Some(call_id) = item.call_id.as_ref() else {
        tracing::debug!("Skipping hosted tool_search_output without call_id");
        return Ok(None);
    };
    let output = serde_json::to_string(item.tools.as_deref().unwrap_or_default())
        .map_err(|error| ConversionError::InvalidToolArguments(error.to_string()))?;
    Ok(Some(json!([
        {
            "type": "tool_result",
            "tool_use_id": call_id,
            "content": output,
            "is_error": false
        }
    ])))
}

fn convert_function_call_item(
    item: &ResponseInputItem,
) -> Result<serde_json::Value, ConversionError> {
    let call_id = item
        .call_id
        .as_ref()
        .ok_or(ConversionError::MissingToolCallId)?;
    let name = item.name.as_ref().ok_or_else(|| {
        ConversionError::UnsupportedContentPart("function_call missing name".to_string())
    })?;
    let arguments = parse_tool_arguments(item.arguments.as_deref().unwrap_or(""))?;
    let internal_name = flattened_tool_name(item.namespace.as_deref(), name);

    Ok(json!([
        {
            "type": "tool_use",
            "id": call_id,
            "name": internal_name,
            "input": arguments
        }
    ]))
}

fn convert_custom_tool_call_item(
    item: &ResponseInputItem,
) -> Result<serde_json::Value, ConversionError> {
    let call_id = item
        .call_id
        .as_ref()
        .ok_or(ConversionError::MissingToolCallId)?;
    let name = item.name.as_ref().ok_or_else(|| {
        ConversionError::UnsupportedContentPart("custom_tool_call missing name".to_string())
    })?;
    let internal_name = flattened_tool_name(item.namespace.as_deref(), name);

    Ok(json!([
        {
            "type": "tool_use",
            "id": call_id,
            "name": internal_name,
            "input": {"input": item.input.clone().unwrap_or_default()}
        }
    ]))
}

fn convert_function_call_output(
    item: &ResponseInputItem,
) -> Result<serde_json::Value, ConversionError> {
    let call_id = item
        .call_id
        .as_ref()
        .ok_or(ConversionError::MissingToolCallId)?;
    let output = convert_response_output_content(item.output.as_ref())?;
    let mut blocks = vec![json!({
        "type": "tool_result",
        "tool_use_id": call_id,
        "content": output.content,
        "is_error": output.is_error
    })];
    blocks.extend(output.attachments);

    Ok(json!(blocks))
}

fn flatten_response_text(content: Option<&ResponseItemContent>) -> Result<String, ConversionError> {
    let Some(content) = content else {
        return Ok(String::new());
    };

    match content {
        ResponseItemContent::Text(text) => Ok(text.clone()),
        ResponseItemContent::Parts(parts) => {
            let mut values = Vec::new();
            for part in parts {
                match part.part_type.as_str() {
                    "text" | "input_text" | "output_text" => {
                        if let Some(text) = &part.text {
                            values.push(text.clone());
                        }
                    }
                    "refusal" => {
                        if let Some(text) = part.refusal.as_ref().or(part.text.as_ref()) {
                            values.push(text.clone());
                        }
                    }
                    "input_image" | "image_url" | "image" | "input_audio" | "audio"
                    | "input_file" | "file" => {
                        tracing::debug!(
                            part_type = %part.part_type,
                            "Skipping non-text instruction Responses content part"
                        );
                    }
                    "encrypted_content" => {
                        tracing::debug!(
                            has_content = part.encrypted_content.is_some(),
                            "Skipping encrypted instruction Responses content part"
                        );
                    }
                    "" => {
                        if let Some(text) = &part.text {
                            values.push(text.clone());
                        }
                    }
                    other => {
                        tracing::debug!(
                            part_type = other,
                            "Skipping unknown instruction Responses content part"
                        );
                    }
                }
            }
            Ok(values.join("\n"))
        }
        ResponseItemContent::Json(value) => Ok(flatten_raw_response_text(value)),
    }
}

fn convert_response_content_part(
    part: &ResponseContentPart,
) -> Result<serde_json::Value, ConversionError> {
    match part.part_type.as_str() {
        "text" | "input_text" | "output_text" => Ok(response_text_block(
            part.text.as_deref().unwrap_or_default(),
        )),
        "refusal" => Ok(response_text_block(
            part.refusal
                .as_deref()
                .or(part.text.as_deref())
                .unwrap_or_default(),
        )),
        "input_image" | "image_url" => convert_response_image_part(part),
        "image" => convert_embedded_image_part(part),
        "input_audio" | "audio" => Ok(response_audio_placeholder(
            part.audio_url
                .as_deref()
                .or_else(|| part.data.as_deref())
                .or_else(|| part.input_audio.as_ref().and_then(|value| value.as_str())),
        )),
        "input_file" | "file" => Ok(response_file_placeholder(
            part.filename.as_deref(),
            part.file_id.as_deref(),
            part.file_data.as_deref(),
        )),
        "encrypted_content" => {
            tracing::debug!(
                has_content = part.encrypted_content.is_some(),
                "Skipping encrypted user Responses content part"
            );
            Ok(response_text_block(
                "[Encrypted tool context omitted because it cannot be decrypted by this upstream]",
            ))
        }
        other => {
            tracing::debug!(
                part_type = other,
                "Replacing unknown user Responses content part with a compatibility marker"
            );
            Ok(response_text_block(&format!(
                "[Unsupported Responses content part omitted: {other}]"
            )))
        }
    }
}

fn convert_response_image_part(
    part: &ResponseContentPart,
) -> Result<serde_json::Value, ConversionError> {
    if let Some(image_url) = part.image_url.as_ref() {
        return convert_image_part(Some(image_url));
    }

    if let Some(data) = part.data.as_deref() {
        return convert_embedded_image_data(data, part.mime_type.as_deref());
    }

    let label = part
        .file_id
        .as_deref()
        .or(part.filename.as_deref())
        .unwrap_or("image");
    Ok(response_text_block(&format!(
        "[Image attachment omitted: {label}; the Kiro upstream accepts inline data URLs only]"
    )))
}

fn convert_embedded_image_part(
    part: &ResponseContentPart,
) -> Result<serde_json::Value, ConversionError> {
    let Some(data) = part.data.as_deref() else {
        return Ok(response_text_block(
            "[Image attachment omitted: image data was not provided]",
        ));
    };
    convert_embedded_image_data(data, part.mime_type.as_deref())
}

fn convert_embedded_image_data(
    data: &str,
    mime_type: Option<&str>,
) -> Result<serde_json::Value, ConversionError> {
    let image_url = if data.starts_with("data:") {
        data.to_string()
    } else {
        format!(
            "data:{};base64,{data}",
            mime_type.unwrap_or("application/octet-stream")
        )
    };
    convert_image_part(Some(&ImageUrlField::String(image_url)))
}

/// Convert a content value that did not match the strongly typed Responses
/// content representation. This is intentionally best-effort: new Responses
/// content variants should not make an otherwise usable turn fail decoding.
fn convert_raw_response_message_content(
    value: &serde_json::Value,
) -> Result<serde_json::Value, ConversionError> {
    match value {
        serde_json::Value::String(text) => Ok(json!(text)),
        serde_json::Value::Array(values) => {
            let mut blocks = Vec::new();
            for value in values {
                blocks.push(convert_raw_response_content_part(value)?);
            }
            Ok(json!(blocks))
        }
        serde_json::Value::Null => Ok(json!("")),
        value => Ok(json!([convert_raw_response_content_part(value)?])),
    }
}

fn convert_raw_response_content_part(
    value: &serde_json::Value,
) -> Result<serde_json::Value, ConversionError> {
    if let Some(text) = value.as_str() {
        return Ok(response_text_block(text));
    }

    if let Ok(part) = serde_json::from_value::<ResponseContentPart>(value.clone()) {
        // An object with an explicit `content` field is commonly an MCP-style
        // wrapper. Render its nested content instead of exposing the wrapper
        // as an opaque string.
        if part.part_type.is_empty()
            && let Some(content) = value.get("content")
        {
            return convert_raw_response_message_content(content);
        }
        return convert_response_content_part(&part);
    }

    Ok(response_text_block(&value.to_string()))
}

fn collect_raw_assistant_blocks(value: &serde_json::Value, blocks: &mut Vec<serde_json::Value>) {
    match value {
        serde_json::Value::String(text) => blocks.push(response_text_block(text)),
        serde_json::Value::Array(values) => {
            for value in values {
                collect_raw_assistant_blocks(value, blocks);
            }
        }
        serde_json::Value::Object(object) => match object.get("type").and_then(|v| v.as_str()) {
            Some("text") | Some("input_text") | Some("output_text") => {
                if let Some(text) = object.get("text").and_then(|v| v.as_str()) {
                    blocks.push(response_text_block(text));
                }
            }
            Some("refusal") => {
                if let Some(text) = object
                    .get("refusal")
                    .or_else(|| object.get("text"))
                    .and_then(|v| v.as_str())
                {
                    blocks.push(response_text_block(text));
                }
            }
            Some(_) => {}
            None => {
                if let Some(content) = object.get("content") {
                    collect_raw_assistant_blocks(content, blocks);
                } else if let Some(text) = object.get("text").and_then(|v| v.as_str()) {
                    blocks.push(response_text_block(text));
                }
            }
        },
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

fn flatten_raw_response_text(value: &serde_json::Value) -> String {
    let mut values = Vec::new();
    collect_raw_text_values(value, &mut values);
    values.join("\n")
}

fn collect_raw_text_values(value: &serde_json::Value, values: &mut Vec<String>) {
    match value {
        serde_json::Value::String(text) => {
            if !text.is_empty() {
                values.push(text.clone());
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_raw_text_values(item, values);
            }
        }
        serde_json::Value::Object(object) => match object.get("type").and_then(|v| v.as_str()) {
            Some("text") | Some("input_text") | Some("output_text") => {
                if let Some(text) = object.get("text").and_then(|v| v.as_str()) {
                    values.push(text.to_string());
                }
            }
            Some("refusal") => {
                if let Some(text) = object
                    .get("refusal")
                    .or_else(|| object.get("text"))
                    .and_then(|v| v.as_str())
                {
                    values.push(text.to_string());
                }
            }
            Some(_) => {}
            None => {
                if let Some(content) = object.get("content") {
                    collect_raw_text_values(content, values);
                } else if let Some(text) = object.get("text").and_then(|v| v.as_str()) {
                    values.push(text.to_string());
                }
            }
        },
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

#[derive(Debug)]
struct ResponseToolOutput {
    content: serde_json::Value,
    attachments: Vec<serde_json::Value>,
    is_error: bool,
}

fn convert_response_output_content(
    output: Option<&ResponseOutputContent>,
) -> Result<ResponseToolOutput, ConversionError> {
    let Some(output) = output else {
        return Ok(ResponseToolOutput {
            content: json!(""),
            attachments: Vec::new(),
            is_error: false,
        });
    };

    match output {
        ResponseOutputContent::Text(text) => Ok(ResponseToolOutput {
            content: json!(text),
            attachments: Vec::new(),
            is_error: false,
        }),
        ResponseOutputContent::Parts(parts) => convert_response_output_parts(parts),
        ResponseOutputContent::Json(value) => convert_json_tool_output(value),
    }
}

fn convert_response_output_parts(
    parts: &[super::types::ResponseOutputPart],
) -> Result<ResponseToolOutput, ConversionError> {
    let mut blocks = Vec::new();
    let mut attachments = Vec::new();
    for part in parts {
        append_response_output_part(part, &mut blocks, &mut attachments)?;
    }
    Ok(ResponseToolOutput {
        content: json!(blocks),
        attachments,
        is_error: false,
    })
}

fn convert_json_tool_output(
    value: &serde_json::Value,
) -> Result<ResponseToolOutput, ConversionError> {
    let is_error = response_output_is_error(value);
    let mut blocks = Vec::new();
    let mut attachments = Vec::new();
    let content = value
        .get("content")
        .or_else(|| value.get("content_items"))
        .filter(|content| !content.is_null());

    if let Some(content) = content {
        if let Some(parts) = content.as_array() {
            for part in parts {
                append_raw_response_output_part(part, &mut blocks, &mut attachments)?;
            }
        } else {
            append_raw_response_output_part(content, &mut blocks, &mut attachments)?;
        }
    } else if value.is_array() {
        for part in value.as_array().into_iter().flatten() {
            append_raw_response_output_part(part, &mut blocks, &mut attachments)?;
        }
    } else if value.is_string() {
        blocks.push(response_text_block(value.as_str().unwrap_or_default()));
    } else if let Some(structured) = value
        .get("structuredContent")
        .or_else(|| value.get("structured_content"))
    {
        blocks.push(response_text_block(&structured.to_string()));
    } else if value.get("type").is_some() {
        append_raw_response_output_part(value, &mut blocks, &mut attachments)?;
    } else {
        blocks.push(response_text_block(&value.to_string()));
    }

    Ok(ResponseToolOutput {
        content: json!(blocks),
        attachments,
        is_error,
    })
}

fn append_response_output_part(
    part: &super::types::ResponseOutputPart,
    blocks: &mut Vec<serde_json::Value>,
    attachments: &mut Vec<serde_json::Value>,
) -> Result<(), ConversionError> {
    match part.part_type.as_str() {
        "text" | "input_text" | "output_text" => {
            if let Some(text) = &part.text {
                blocks.push(response_text_block(text));
            }
        }
        "refusal" => {
            if let Some(text) = part.refusal.as_ref().or(part.text.as_ref()) {
                blocks.push(response_text_block(text));
            }
        }
        "input_image" | "image_url" => match convert_response_output_image_part(part) {
            Ok(image) => attachments.push(image),
            Err(error) => {
                tracing::debug!(%error, "Replacing unsupported Responses output image");
                blocks.push(response_text_block(
                    "[Image attachment omitted: the Kiro upstream accepts inline data URLs only]",
                ));
            }
        },
        "image" => match part.data.as_deref() {
            Some(data) => match convert_embedded_image_data(data, part.mime_type.as_deref()) {
                Ok(image) => attachments.push(image),
                Err(error) => {
                    tracing::debug!(%error, "Replacing invalid Responses output image");
                    blocks.push(response_text_block(
                        "[Image attachment omitted: invalid image data]",
                    ));
                }
            },
            None => blocks.push(response_text_block(
                "[Image attachment omitted: image data was not provided]",
            )),
        },
        "input_audio" | "audio" => blocks.push(response_audio_placeholder(
            part.audio_url
                .as_deref()
                .or_else(|| part.data.as_deref())
                .or_else(|| part.input_audio.as_ref().and_then(|value| value.as_str())),
        )),
        "input_file" | "file" => blocks.push(response_file_placeholder(
            part.filename.as_deref(),
            part.file_id.as_deref(),
            part.file_data.as_deref(),
        )),
        "encrypted_content" => {
            tracing::debug!(
                has_content = part.encrypted_content.is_some(),
                "Skipping encrypted Responses tool output content"
            );
            blocks.push(response_text_block(
                "[Encrypted tool output omitted because it cannot be decrypted by this upstream]",
            ));
        }
        "" => {
            if let Some(text) = &part.text {
                blocks.push(response_text_block(text));
            }
        }
        other => {
            tracing::debug!(
                part_type = other,
                "Replacing unknown Responses tool output content with a compatibility marker"
            );
            if let Some(text) = &part.text {
                blocks.push(response_text_block(text));
            } else {
                blocks.push(response_text_block(&format!(
                    "[Unsupported tool output content omitted: {other}]"
                )));
            }
        }
    }
    Ok(())
}

fn append_raw_response_output_part(
    value: &serde_json::Value,
    blocks: &mut Vec<serde_json::Value>,
    attachments: &mut Vec<serde_json::Value>,
) -> Result<(), ConversionError> {
    if let Some(text) = value.as_str() {
        blocks.push(response_text_block(text));
        return Ok(());
    }

    if value
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_some()
        && let Ok(part) = serde_json::from_value::<super::types::ResponseOutputPart>(value.clone())
    {
        return append_response_output_part(&part, blocks, attachments);
    }

    if let Some(content) = value.get("content") {
        if let Some(parts) = content.as_array() {
            for part in parts {
                append_raw_response_output_part(part, blocks, attachments)?;
            }
        } else {
            append_raw_response_output_part(content, blocks, attachments)?;
        }
        return Ok(());
    }

    if let Some(text) = value.get("text").and_then(serde_json::Value::as_str) {
        blocks.push(response_text_block(text));
    } else {
        blocks.push(response_text_block(&value.to_string()));
    }
    Ok(())
}

fn convert_response_output_image_part(
    part: &super::types::ResponseOutputPart,
) -> Result<serde_json::Value, ConversionError> {
    if let Some(image_url) = part.image_url.as_ref() {
        return convert_image_part(Some(image_url));
    }
    let Some(data) = part.data.as_deref() else {
        return Err(ConversionError::UnsupportedImageUrl(String::new()));
    };
    convert_embedded_image_data(data, part.mime_type.as_deref())
}

fn response_output_is_error(value: &serde_json::Value) -> bool {
    value
        .get("isError")
        .or_else(|| value.get("is_error"))
        .or_else(|| value.get("error"))
        .and_then(serde_json::Value::as_bool)
        .or_else(|| {
            value
                .get("status")
                .and_then(serde_json::Value::as_str)
                .map(|status| matches!(status, "error" | "failed" | "failure"))
        })
        .unwrap_or(false)
}

fn response_text_block(text: &str) -> serde_json::Value {
    json!({"type": "text", "text": text})
}

fn response_audio_placeholder(audio_url: Option<&str>) -> serde_json::Value {
    let media_type = audio_url
        .and_then(|url| url.strip_prefix("data:"))
        .and_then(|value| value.split_once(';').map(|(media_type, _)| media_type));
    let suffix = media_type
        .map(|value| format!(" ({value})"))
        .unwrap_or_default();
    response_text_block(&format!(
        "[Audio attachment omitted: the Kiro upstream does not support audio input{suffix}]"
    ))
}

fn response_file_placeholder(
    filename: Option<&str>,
    file_id: Option<&str>,
    file_data: Option<&str>,
) -> serde_json::Value {
    let label = filename
        .or(file_id)
        .or_else(|| file_data.map(|_| "inline file"))
        .unwrap_or("file");
    response_text_block(&format!(
        "[File attachment omitted: {label}; the Kiro upstream accepts text and images only]"
    ))
}

fn convert_image_part(
    image_url: Option<&ImageUrlField>,
) -> Result<serde_json::Value, ConversionError> {
    let Some(image_url) = image_url else {
        return Err(ConversionError::UnsupportedImageUrl(String::new()));
    };

    let url = image_url.url();
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ConversionError::UnsupportedImageUrl(url.to_string()));
    };

    let Some((media_type, data)) = rest.split_once(";base64,") else {
        return Err(ConversionError::UnsupportedImageUrl(url.to_string()));
    };

    Ok(json!({
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": data
        }
    }))
}

fn convert_chat_tools(
    tools: Option<&Vec<ChatToolDefinition>>,
) -> Result<Option<Vec<AnthropicTool>>, ConversionError> {
    let Some(tools) = tools else {
        return Ok(None);
    };

    let mut anthropic_tools = Vec::new();
    for tool in tools {
        if tool.tool_type != "function" {
            return Err(ConversionError::UnsupportedToolType(tool.tool_type.clone()));
        }

        anthropic_tools.push(AnthropicTool {
            tool_type: None,
            name: tool.function.name.clone(),
            description: tool.function.description.clone(),
            input_schema: schema_to_hashmap(&tool.function.parameters),
            max_uses: None,
        });
    }

    Ok(Some(anthropic_tools))
}

fn convert_response_tools(
    tools: &[ResponseToolDefinition],
) -> Result<
    (
        Option<Vec<AnthropicTool>>,
        HashMap<String, ResponseToolRoute>,
    ),
    ConversionError,
> {
    let mut anthropic_tools = Vec::new();
    let mut tool_routes = HashMap::new();
    for tool in tools {
        convert_response_tool(tool, None, &mut anthropic_tools, &mut tool_routes)?;
    }

    Ok((
        (!anthropic_tools.is_empty()).then_some(anthropic_tools),
        tool_routes,
    ))
}

fn convert_response_tool(
    tool: &ResponseToolDefinition,
    namespace: Option<&str>,
    anthropic_tools: &mut Vec<AnthropicTool>,
    tool_routes: &mut HashMap<String, ResponseToolRoute>,
) -> Result<(), ConversionError> {
    match tool.tool_type.as_str() {
        "function" => push_response_tool(
            tool,
            namespace,
            ResponseToolKind::Function,
            tool.description.clone(),
            tool.parameters.clone(),
            anthropic_tools,
            tool_routes,
        ),
        "custom" => {
            let format = tool
                .format
                .as_ref()
                .and_then(|value| serde_json::to_string(value).ok())
                .unwrap_or_else(|| "freeform text".to_string());
            let description = format!(
                "{}\n\nProvide the freeform tool input in the `input` string field. Format: {}",
                tool.description, format
            );
            push_response_tool(
                tool,
                namespace,
                ResponseToolKind::Custom,
                description,
                json!({
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "Freeform input for this tool"
                        }
                    },
                    "required": ["input"],
                    "additionalProperties": false
                }),
                anthropic_tools,
                tool_routes,
            )
        }
        "namespace" => {
            if tool.name.is_empty() {
                return Err(ConversionError::UnsupportedToolType(
                    "namespace missing name".to_string(),
                ));
            }
            for nested in tool.tools.as_deref().unwrap_or_default() {
                convert_response_tool(nested, Some(&tool.name), anthropic_tools, tool_routes)?;
            }
            Ok(())
        }
        // Hosted and future tool kinds have no client-side Kiro equivalent. Ignoring an
        // unsupported definition keeps function/custom tools usable and makes protocol
        // additions forward-compatible instead of rejecting the entire turn.
        other => {
            tracing::debug!(
                tool_type = other,
                "Skipping unsupported hosted Responses tool"
            );
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_response_tool(
    tool: &ResponseToolDefinition,
    namespace: Option<&str>,
    kind: ResponseToolKind,
    description: String,
    parameters: serde_json::Value,
    anthropic_tools: &mut Vec<AnthropicTool>,
    tool_routes: &mut HashMap<String, ResponseToolRoute>,
) -> Result<(), ConversionError> {
    if tool.name.is_empty() {
        return Err(ConversionError::UnsupportedToolType(format!(
            "{} missing name",
            tool.tool_type
        )));
    }

    let wire_namespace = namespace.filter(|value| *value != "functions");
    let internal_name = flattened_tool_name(wire_namespace, &tool.name);
    anthropic_tools.push(AnthropicTool {
        tool_type: None,
        name: internal_name.clone(),
        description,
        input_schema: schema_to_hashmap(&parameters),
        max_uses: None,
    });
    tool_routes.insert(
        internal_name,
        ResponseToolRoute {
            name: tool.name.clone(),
            namespace: wire_namespace.map(str::to_string),
            kind,
        },
    );
    Ok(())
}

fn flattened_tool_name(namespace: Option<&str>, name: &str) -> String {
    match namespace.filter(|value| *value != "functions") {
        Some(namespace) => format!("{namespace}__{name}"),
        None => name.to_string(),
    }
}

fn schema_to_hashmap(schema: &serde_json::Value) -> HashMap<String, serde_json::Value> {
    use crate::anthropic::converter::normalize_json_schema;

    // 规范化 JSON Schema，修复 required: null、properties: null 等问题
    let normalized = normalize_json_schema(schema.clone());

    match normalized {
        serde_json::Value::Object(map) => map.into_iter().collect(),
        _ => json!({
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": true
        })
        .as_object()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .collect(),
    }
}

fn parse_tool_arguments(arguments: &str) -> Result<serde_json::Value, ConversionError> {
    if arguments.trim().is_empty() {
        return Ok(json!({}));
    }

    serde_json::from_str(arguments)
        .map_err(|e| ConversionError::InvalidToolArguments(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::types::{
        ChatMessage, ChatToolDefinition, FunctionDefinition, ResponseInput, ResponseInputItem,
        ResponseItemContent, ResponseOutputContent, ResponseToolDefinition, ResponsesRequest,
        ToolCall, ToolCallFunction,
    };

    #[test]
    fn test_convert_chat_request_with_tool_history() {
        let req = ChatCompletionsRequest {
            model: "claude-sonnet-4-6".to_string(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: Some(MessageContent::Text("You are helpful.".to_string())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: Some(MessageContent::Text("Read the file".to_string())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "assistant".to_string(),
                    content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_123".to_string(),
                        call_type: "function".to_string(),
                        function: ToolCallFunction {
                            name: "read_file".to_string(),
                            arguments: "{\"path\":\"/tmp/a.txt\"}".to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "tool".to_string(),
                    content: Some(MessageContent::Text("file content".to_string())),
                    tool_calls: None,
                    tool_call_id: Some("call_123".to_string()),
                    name: Some("read_file".to_string()),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: Some(MessageContent::Text("Summarize it".to_string())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
            ],
            stream: false,
            max_tokens: Some(1024),
            max_completion_tokens: None,
            tools: Some(vec![ChatToolDefinition {
                tool_type: "function".to_string(),
                function: FunctionDefinition {
                    name: "read_file".to_string(),
                    description: "Read a file".to_string(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"}
                        },
                        "required": ["path"]
                    }),
                },
            }]),
            tool_choice: None,
            user: Some("user-1".to_string()),
            stream_options: None,
            reasoning_effort: None,
        };

        let converted = convert_chat_request(&req).expect("should convert");

        assert_eq!(converted.system.as_ref().map(|v| v.len()), Some(1));
        assert_eq!(converted.messages.len(), 4);
        assert_eq!(converted.messages[1].role, "assistant");
        assert_eq!(converted.messages[2].role, "user");
        assert_eq!(
            converted.messages[2].content[0]["type"],
            serde_json::Value::String("tool_result".to_string())
        );
    }

    #[test]
    fn test_convert_chat_request_rejects_remote_image() {
        let req = ChatCompletionsRequest {
            model: "claude-sonnet-4-6".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Parts(vec![ContentPart {
                    part_type: "image_url".to_string(),
                    text: None,
                    image_url: Some(ImageUrlField::Object {
                        url: "https://example.com/a.png".to_string(),
                        detail: None,
                    }),
                }])),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            tools: None,
            tool_choice: None,
            user: None,
            stream_options: None,
            reasoning_effort: None,
        };

        let err = convert_chat_request(&req).expect_err("should reject");
        assert!(err.to_string().contains("data URL"));
    }

    #[test]
    fn test_convert_responses_request_with_function_items() {
        let req = ResponsesRequest {
            model: "claude-sonnet-4-6".to_string(),
            input: Some(ResponseInput::Items(vec![
                ResponseInputItem {
                    item_type: Some("message".to_string()),
                    role: Some("user".to_string()),
                    content: Some(ResponseItemContent::Text("Read file".to_string())),
                    call_id: None,
                    output: None,
                    name: None,
                    arguments: None,
                    input: None,
                    namespace: None,
                    tools: None,
                    extra: HashMap::new(),
                },
                ResponseInputItem {
                    item_type: Some("function_call".to_string()),
                    role: None,
                    content: None,
                    call_id: Some("call_1".to_string()),
                    output: None,
                    name: Some("read_file".to_string()),
                    arguments: Some("{\"path\":\"/tmp/a.txt\"}".to_string()),
                    input: None,
                    namespace: None,
                    tools: None,
                    extra: HashMap::new(),
                },
                ResponseInputItem {
                    item_type: Some("function_call_output".to_string()),
                    role: None,
                    content: None,
                    call_id: Some("call_1".to_string()),
                    output: Some(ResponseOutputContent::Text("hello".to_string())),
                    name: None,
                    arguments: None,
                    input: None,
                    namespace: None,
                    tools: None,
                    extra: HashMap::new(),
                },
                ResponseInputItem {
                    item_type: Some("message".to_string()),
                    role: Some("user".to_string()),
                    content: Some(ResponseItemContent::Text("Summarize".to_string())),
                    call_id: None,
                    output: None,
                    name: None,
                    arguments: None,
                    input: None,
                    namespace: None,
                    tools: None,
                    extra: HashMap::new(),
                },
            ])),
            instructions: Some("Be concise".to_string()),
            stream: false,
            max_output_tokens: Some(512),
            tools: Some(vec![ResponseToolDefinition {
                tool_type: "function".to_string(),
                name: "read_file".to_string(),
                description: "Read a file".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }),
                strict: Some(true),
                tools: None,
                format: None,
            }]),
            tool_choice: None,
            user: None,
            stream_options: None,
        };

        let converted = convert_responses_request(&req).expect("should convert");
        assert_eq!(converted.system.as_ref().map(|v| v.len()), Some(1));
        assert_eq!(converted.messages.len(), 4);
        assert_eq!(converted.messages[1].role, "assistant");
        assert_eq!(converted.messages[2].role, "user");
        assert_eq!(converted.tools.as_ref().unwrap()[0].name, "read_file");
        assert_eq!(
            converted.messages[2].content[0]["type"],
            serde_json::Value::String("tool_result".to_string())
        );
    }

    #[test]
    fn test_convert_codex_responses_lite_additional_tools() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "functions",
                            "description": "Built-in tools",
                            "tools": [
                                {
                                    "type": "custom",
                                    "name": "exec",
                                    "description": "Run JavaScript",
                                    "format": {
                                        "type": "grammar",
                                        "syntax": "lark",
                                        "definition": "start: /[\\s\\S]+/"
                                    }
                                },
                                {
                                    "type": "function",
                                    "name": "wait",
                                    "description": "Wait for a running cell",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"cell_id": {"type": "string"}},
                                        "required": ["cell_id"]
                                    }
                                }
                            ]
                        },
                        {
                            "type": "namespace",
                            "name": "collaboration",
                            "description": "Agent tools",
                            "tools": [{
                                "type": "function",
                                "name": "list_agents",
                                "description": "List agents",
                                "parameters": {"type": "object", "properties": {}}
                            }]
                        }
                    ]
                },
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "Be concise"}]
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Inspect the workspace"}]
                }
            ]
        }))
        .expect("Responses Lite request should deserialize");

        let converted =
            convert_responses_request_with_routes(&req).expect("should convert Responses Lite");
        let tools = converted.request.tools.as_ref().expect("converted tools");
        assert_eq!(tools.len(), 3);
        assert_eq!(tools[0].name, "exec");
        assert_eq!(tools[1].name, "wait");
        assert_eq!(tools[2].name, "collaboration__list_agents");
        assert_eq!(converted.tool_routes["exec"].kind, ResponseToolKind::Custom);
        assert_eq!(
            converted.tool_routes["collaboration__list_agents"]
                .namespace
                .as_deref(),
            Some("collaboration")
        );
        assert_eq!(converted.request.messages.len(), 1);
        assert_eq!(converted.request.system.as_ref().map(Vec::len), Some(1));
    }

    #[test]
    fn test_convert_codex_custom_tool_history() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {"type": "message", "role": "user", "content": "Run a command"},
                {
                    "type": "custom_tool_call",
                    "call_id": "call_exec",
                    "name": "exec",
                    "input": "await tools.exec_command({cmd: \"pwd\"})"
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_exec",
                    "output": "D:/nim"
                },
                {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
                {"type": "message", "role": "user", "content": "Continue"}
            ]
        }))
        .expect("custom tool history should deserialize");

        let converted = convert_responses_request(&req).expect("custom history should convert");
        assert_eq!(converted.messages.len(), 4);
        assert_eq!(converted.messages[1].content[0]["name"], "exec");
        assert_eq!(
            converted.messages[1].content[0]["input"]["input"],
            "await tools.exec_command({cmd: \"pwd\"})"
        );
        assert_eq!(converted.messages[2].content[0]["type"], "tool_result");
    }

    #[test]
    fn test_convert_codex_structured_tool_output_input_text() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {"type": "message", "role": "user", "content": "Run a command"},
                {
                    "type": "custom_tool_call",
                    "call_id": "call_exec",
                    "name": "exec",
                    "input": "await tools.exec_command({cmd: \"pwd\"})"
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_exec",
                    "output": [
                        {"type": "input_text", "text": "Wall time: 0.1 seconds"},
                        {"type": "input_text", "text": "Output:\nD:/nim"}
                    ]
                },
                {"type": "message", "role": "user", "content": "Continue"}
            ]
        }))
        .expect("structured Codex tool output should deserialize");

        let converted = convert_responses_request(&req)
            .expect("input_text tool output should convert without rejection");
        let tool_result = &converted.messages[2].content[0];
        assert_eq!(tool_result["type"], "tool_result");
        assert_eq!(tool_result["content"][0]["text"], "Wall time: 0.1 seconds");
        assert_eq!(tool_result["content"][1]["text"], "Output:\nD:/nim");
    }

    #[test]
    fn test_convert_codex_content_item_compatibility_matrix() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {"type": "input_text", "text": "Be concise"},
                        {"type": "encrypted_content", "encrypted_content": "opaque"}
                    ]
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Inspect this"},
                        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
                        {"type": "input_audio", "audio_url": "data:audio/wav;base64,YXVkaW8="},
                        {"type": "input_file", "filename": "notes.txt", "file_data": "bm90ZXM="}
                    ]
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Checked"},
                        {"type": "refusal", "refusal": "Cannot do that"}
                    ]
                },
                {"type": "message", "role": "user", "content": "Continue"}
            ]
        }))
        .expect("Codex content matrix should deserialize");

        let converted = convert_responses_request(&req).expect("content matrix should convert");
        assert_eq!(converted.system.as_ref().map(Vec::len), Some(1));
        assert_eq!(converted.messages[0].content[0]["text"], "Inspect this");
        assert_eq!(converted.messages[0].content[1]["type"], "image");
        assert!(
            converted.messages[0].content[2]["text"]
                .as_str()
                .is_some_and(|text| text.contains("Audio attachment omitted"))
        );
        assert!(
            converted.messages[0].content[3]["text"]
                .as_str()
                .is_some_and(|text| text.contains("notes.txt"))
        );
        assert_eq!(converted.messages[1].content[0]["text"], "Checked");
        assert_eq!(converted.messages[1].content[1]["text"], "Cannot do that");
    }

    #[test]
    fn test_convert_codex_mcp_tool_output_multimodal_object() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {"type": "message", "role": "user", "content": "Inspect tool result"},
                {
                    "type": "mcp_call",
                    "call_id": "call_mcp",
                    "name": "inspect",
                    "arguments": {"path": "image.png"}
                },
                {
                    "type": "mcp_tool_call_output",
                    "call_id": "call_mcp",
                    "output": {
                        "content": [
                            {"type": "text", "text": "Screenshot"},
                            {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"},
                            {"type": "audio", "data": "YXVkaW8=", "mimeType": "audio/wav"}
                        ],
                        "isError": false
                    }
                },
                {"type": "message", "role": "user", "content": "Continue"}
            ]
        }))
        .expect("MCP output object should deserialize");

        let converted = convert_responses_request(&req).expect("MCP output should convert");
        assert_eq!(converted.messages[1].content[0]["name"], "inspect");
        assert_eq!(converted.messages[2].content[0]["type"], "tool_result");
        assert_eq!(converted.messages[2].content[1]["type"], "image");
        assert!(
            converted.messages[2].content[0]["content"][1]["text"]
                .as_str()
                .is_some_and(|text| text.contains("Audio attachment omitted"))
        );
    }

    #[test]
    fn test_convert_codex_tool_search_history_and_discovered_tools() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {"type": "message", "role": "user", "content": "Find a calendar tool"},
                {
                    "type": "tool_search_call",
                    "call_id": "search_1",
                    "execution": "client",
                    "arguments": {"query": "calendar create", "limit": 1}
                },
                {
                    "type": "tool_search_output",
                    "call_id": "search_1",
                    "status": "completed",
                    "execution": "client",
                    "tools": [{
                        "type": "function",
                        "name": "calendar_create",
                        "description": "Create an event",
                        "parameters": {"type": "object", "properties": {}}
                    }]
                },
                {"type": "message", "role": "user", "content": "Continue"}
            ]
        }))
        .expect("tool search history should deserialize");

        let converted =
            convert_responses_request(&req).expect("tool search history should convert");
        assert_eq!(converted.messages[1].content[0]["name"], "tool_search");
        assert_eq!(converted.messages[2].content[0]["type"], "tool_result");
        assert_eq!(converted.tools.as_ref().unwrap()[0].name, "calendar_create");
    }

    #[test]
    fn test_convert_responses_single_input_item() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": {
                "type": "message",
                "role": "user",
                "content": {"type": "input_text", "text": "Hello"}
            }
        }))
        .expect("a single Responses input item should deserialize");

        let converted = convert_responses_request(&req).expect("single input item should convert");
        assert_eq!(converted.messages.len(), 1);
        assert_eq!(converted.messages[0].content[0]["text"], "Hello");
    }

    #[test]
    fn test_convert_codex_ignores_non_message_and_future_items() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "input": [
                {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
                {"type": "compaction", "encrypted_content": "opaque"},
                {"type": "compaction_summary", "encrypted_content": "opaque"},
                {"type": "compaction_trigger"},
                {"type": "context_compaction", "encrypted_content": "opaque"},
                {"type": "web_search_call", "status": "completed"},
                {"type": "image_generation_call", "status": "completed", "result": "..."},
                {"type": "future_server_metadata", "value": 1},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]}
            ],
            "tools": [
                null,
                "future_metadata",
                {"type": "file_search", "vector_store_ids": ["vs_1"]},
                {"type": "function", "name": "ping", "parameters": {"type": "object", "properties": {}}}
            ]
        }))
        .expect("future-compatible items should deserialize");

        let converted = convert_responses_request(&req).expect("metadata items should not reject");
        assert_eq!(converted.messages.len(), 1);
        assert_eq!(converted.messages[0].content[0]["text"], "Hello");
        assert_eq!(converted.tools.as_ref().unwrap().len(), 1);
        assert_eq!(converted.tools.as_ref().unwrap()[0].name, "ping");
    }
}
