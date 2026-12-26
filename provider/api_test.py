#!/usr/bin/env python

import argparse
import os
import sys
import time

from dotenv_flow import dotenv_flow
from openai import OpenAI
from openai.types import CompletionUsage

dotenv_flow("dev")

PROVIDERS = {
    "onprem": {
        "base_url_env": "ONPREM_BASE_URL",
        "api_key_env": "ONPREM_API_KEY",
        "default_model": "qwen3.8-flash-next"
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile"
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "meta-llama/llama-3-8b-instruct:free"
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "api_key_env": "CEREBRAS_API_KEY",
        "default_model": "llama3.1-8b"
    }
}

def extract_token_usage(usage: CompletionUsage) -> tuple[int, int | None]:
    """usage から出力トークン数と、そのうち思考部分のトークン数を取り出す"""
    details = usage.completion_tokens_details
    reasoning_tokens = details.reasoning_tokens if details else None
    return usage.completion_tokens, reasoning_tokens


def print_performance_metrics(  # noqa: PLR0913
    start_time: float,
    first_token_time: float,
    first_content_time: float | None,
    end_time: float,
    completion_tokens: int | None,
    reasoning_tokens: int | None,
    chunk_count: int,
) -> None:
    """TTFT・レイテンシ・スループットを表示する"""
    ttft = (first_token_time - start_time) * 1000
    total_latency = (end_time - start_time) * 1000
    generation_time = end_time - first_token_time

    # usage を返さないサーバーではチャンク数で代用する (1チャンク=1トークンとは限らない)
    if completion_tokens is not None:
        output_tokens, source = completion_tokens, "usage"
    else:
        output_tokens, source = chunk_count, "chunk count, estimated"

    print("\n" + "="*40)
    print("📊 Performance Metrics")
    print("="*40)
    print(f"TTFT (Time To First Token): {ttft:.2f} ms")
    # 推論モデルでは思考部分が先に届くため、本文が出始めた時刻も別に表示する
    if first_content_time and first_content_time > first_token_time:
        print(f"Time To First Content     : {(first_content_time - start_time) * 1000:.2f} ms")
    print(f"Total Latency             : {total_latency:.2f} ms")
    print(f"Output Tokens             : {output_tokens} ({source})")
    if reasoning_tokens:
        print(f"  (reasoning tokens)      : {reasoning_tokens}")
    # 最初のトークンは TTFT に含まれるため、残りのトークン数を生成時間で割る
    if generation_time > 0 and output_tokens > 1:
        print(f"Throughput                : {(output_tokens - 1) / generation_time:.2f} tokens/sec")
    print("="*40)


def request_chat_completion_streaming(client: OpenAI, model_name: str, prompts: str) -> None:
    """
    Chat Completions APIをストリーミングモードで呼び出す
    生成されたトークンを逐次受け取る
    """
    print("\n--- Chat Completions ストリーミングリクエスト ---")

    start_time = time.perf_counter()
    first_token_time = None    # 思考部分か本文のどちらかが最初に届いた時刻
    first_content_time = None  # 本文が最初に届いた時刻
    chunk_count = 0
    completion_tokens = None
    reasoning_tokens = None

    try:
        stream = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": prompts }
            ],
            max_tokens=2048,
            temperature=0.0,
            stream=True,
            # 最終チャンクで usage (正確なトークン数) を返してもらう
            stream_options={"include_usage": True},
        )

        print("生成されたテキスト:")
        for chunk in stream:
            # usage は choices が空の最終チャンクに入るため、choices のチェックより先に拾う
            if chunk.usage and chunk.usage.completion_tokens is not None:
                completion_tokens, reasoning_tokens = extract_token_usage(chunk.usage)

            if not chunk.choices:
                continue

            # completions APIの .text ではなく、chat completions APIの .delta.content を使用
            delta = chunk.choices[0].delta
            content = delta.content
            # 推論モデルは本文の前に思考部分を返す (vLLM等は reasoning_content、OpenRouter等は reasoning)
            extra = delta.model_extra or {}
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")

            if content or reasoning:
                now = time.perf_counter()
                if first_token_time is None:
                    first_token_time = now
                if content and first_content_time is None:
                    first_content_time = now
                chunk_count += 1
            if content:
                print(content, end="", flush=True)
        print()

        end_time = time.perf_counter()

        if first_token_time:
            print_performance_metrics(
                start_time, first_token_time, first_content_time, end_time,
                completion_tokens, reasoning_tokens, chunk_count,
            )

    except Exception as e:
        print(f"リクエスト中にエラーが発生しました: {e}")


def resolve_default_model(client: OpenAI) -> str:
    """OpenAI互換エンドポイントの /models からデフォルトモデルを1件取得する"""
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception as e:
        print(f"Warning: Failed to fetch models from endpoint: {e}")

    print("Error: --model is required when using --base-url if the server does not return available models.")
    sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Provider API Test Script")
    parser.add_argument("--provider", "-p", type=str, choices=PROVIDERS.keys(), default="cerebras", help="Select the LLM provider")
    parser.add_argument("--base-url", "-u", type=str, help="Custom OpenAI-compatible API base URL (overrides --provider)")
    parser.add_argument("--api-key", "-k", type=str, help="API key (overrides env var; optional for local servers with --base-url)")
    parser.add_argument("--model", "-m", type=str, help="Override the default model name")

    args = parser.parse_args()

    if args.base_url:
        provider_label = f"custom ({args.base_url})"
        base_url = args.base_url
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "dummy"
        client = OpenAI(base_url=base_url, api_key=api_key)
        model_name = args.model if args.model else resolve_default_model(client)
    else:
        config = PROVIDERS[args.provider]
        provider_label = args.provider
        base_url = config.get("base_url") or os.environ.get(config.get("base_url_env", ""))
        api_key = args.api_key or os.environ.get(config["api_key_env"])

        if not base_url:
            print(f"Error: Environment variable {config['base_url_env']} is not set.")
            sys.exit(1)

        if not api_key:
            print(f"Error: Environment variable {config['api_key_env']} is not set (or pass --api-key).")
            sys.exit(1)

        client = OpenAI(base_url=base_url, api_key=api_key)
        model_name = args.model if args.model else config["default_model"]

    print(f"Testing Provider: {provider_label}")
    print(f"Base URL: {base_url}")
    print(f"Target Model: {model_name}")

    prompts = "仕事の熱意を取り戻すためのアイデアを5つ挙げてください"
    request_chat_completion_streaming(client, model_name, prompts)
