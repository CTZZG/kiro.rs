//! Kiro CLI / Amazon Q for CLI endpoint.

use reqwest::RequestBuilder;
use serde_json::{Map, Value};
use uuid::Uuid;

use super::{KiroEndpoint, RequestContext};

pub const CLI_ENDPOINT_NAME: &str = "cli";

pub struct CliEndpoint;

impl CliEndpoint {
    pub fn new() -> Self {
        Self
    }

    fn api_region<'a>(&self, ctx: &'a RequestContext<'_>) -> &'a str {
        ctx.credentials.effective_api_region(ctx.config)
    }

    fn host(&self, ctx: &RequestContext<'_>) -> String {
        format!("q.{}.amazonaws.com", self.api_region(ctx))
    }

    fn user_agent(&self, ctx: &RequestContext<'_>) -> String {
        format!(
            "aws-sdk-rust/1.3.15 ua/2.1 api/codewhispererstreaming/0.1.14474 os/{} lang/rust/1.92.0 md/appVersion-{} app/AmazonQ-For-CLI",
            ctx.config.system_version, ctx.config.kiro_version
        )
    }

    fn x_amz_user_agent(&self, ctx: &RequestContext<'_>) -> String {
        format!(
            "aws-sdk-rust/1.3.15 ua/2.1 api/codewhispererstreaming/0.1.14474 os/{} lang/rust/1.92.0 m/F app/AmazonQ-For-CLI",
            ctx.config.system_version
        )
    }
}

impl Default for CliEndpoint {
    fn default() -> Self {
        Self::new()
    }
}

impl KiroEndpoint for CliEndpoint {
    fn name(&self) -> &'static str {
        CLI_ENDPOINT_NAME
    }

    fn api_content_type(&self) -> &'static str {
        "application/x-amz-json-1.0"
    }

    fn api_url(&self, ctx: &RequestContext<'_>) -> String {
        format!("https://q.{}.amazonaws.com/", self.api_region(ctx))
    }

    fn mcp_url(&self, ctx: &RequestContext<'_>) -> String {
        format!("https://q.{}.amazonaws.com/mcp", self.api_region(ctx))
    }

    fn decorate_api(&self, req: RequestBuilder, ctx: &RequestContext<'_>) -> RequestBuilder {
        let mut req = req
            .header(
                "x-amz-target",
                "AmazonCodeWhispererStreamingService.GenerateAssistantResponse",
            )
            .header("x-amzn-codewhisperer-optout", "true")
            .header("x-amz-user-agent", self.x_amz_user_agent(ctx))
            .header("user-agent", self.user_agent(ctx))
            .header("host", self.host(ctx))
            .header("amz-sdk-invocation-id", Uuid::new_v4().to_string())
            .header("amz-sdk-request", "attempt=1; max=3")
            .header("Authorization", format!("Bearer {}", ctx.token));

        if ctx.credentials.is_api_key_credential() {
            req = req.header("tokentype", "API_KEY");
        }
        req
    }

    fn decorate_mcp(&self, req: RequestBuilder, ctx: &RequestContext<'_>) -> RequestBuilder {
        let mut req = req
            .header("x-amz-user-agent", self.x_amz_user_agent(ctx))
            .header("user-agent", self.user_agent(ctx))
            .header("host", self.host(ctx))
            .header("amz-sdk-invocation-id", Uuid::new_v4().to_string())
            .header("amz-sdk-request", "attempt=1; max=3")
            .header("Authorization", format!("Bearer {}", ctx.token));

        if let Some(arn) = ctx.credentials.profile_arn_for_request() {
            req = req.header("x-amzn-kiro-profile-arn", arn);
        }
        if ctx.credentials.is_api_key_credential() {
            req = req.header("tokentype", "API_KEY");
        }
        req
    }

    fn transform_api_body(&self, body: &str, _ctx: &RequestContext<'_>) -> String {
        transform_cli_body(body)
    }
}

fn set_cli_origin(value: &mut Value) {
    match value {
        Value::Object(object) => {
            if object.get("origin").and_then(Value::as_str) == Some("AI_EDITOR") {
                object.insert("origin".to_string(), Value::String("KIRO_CLI".to_string()));
            }
            for child in object.values_mut() {
                set_cli_origin(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                set_cli_origin(item);
            }
        }
        _ => {}
    }
}

fn transform_cli_body(body: &str) -> String {
    let Ok(mut json) = serde_json::from_str::<Value>(body) else {
        return body.to_string();
    };

    set_cli_origin(&mut json);

    if let Some(state) = json
        .get_mut("conversationState")
        .and_then(Value::as_object_mut)
    {
        state.remove("agentContinuationId");

        if let Some(history) = state.get_mut("history").and_then(Value::as_array_mut) {
            for message in history {
                if let Some(user_input) = message
                    .get_mut("userInputMessage")
                    .and_then(Value::as_object_mut)
                {
                    user_input.remove("modelId");
                }
            }
        }

        if let Some(user_input) = state
            .get_mut("currentMessage")
            .and_then(Value::as_object_mut)
            .and_then(|message| message.get_mut("userInputMessage"))
            .and_then(Value::as_object_mut)
        {
            let context = user_input
                .entry("userInputMessageContext")
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(context) = context.as_object_mut() {
                context.entry("envState").or_insert_with(|| {
                    let cwd = std::env::current_dir()
                        .map(|path| path.to_string_lossy().to_string())
                        .unwrap_or_else(|_| "/".to_string());
                    serde_json::json!({
                        "operatingSystem": std::env::consts::OS,
                        "currentWorkingDirectory": cwd
                    })
                });
            }
        }
    }

    serde_json::to_string(&json).unwrap_or_else(|_| body.to_string())
}

#[cfg(test)]
mod tests {
    use super::transform_cli_body;
    use serde_json::Value;

    #[test]
    fn transforms_cli_specific_fields() {
        let body = r#"{"conversationState":{"agentContinuationId":"a","history":[{"userInputMessage":{"modelId":"m","origin":"AI_EDITOR"}}],"currentMessage":{"userInputMessage":{"modelId":"m","origin":"AI_EDITOR","userInputMessageContext":{}}}}}"#;
        let result: Value = serde_json::from_str(&transform_cli_body(body)).unwrap();
        let state = &result["conversationState"];

        assert!(state.get("agentContinuationId").is_none());
        assert!(
            state["history"][0]["userInputMessage"]
                .get("modelId")
                .is_none()
        );
        assert_eq!(
            state["currentMessage"]["userInputMessage"]["origin"],
            "KIRO_CLI"
        );
        assert!(
            state["currentMessage"]["userInputMessage"]["userInputMessageContext"]["envState"]
                .is_object()
        );
    }
}
