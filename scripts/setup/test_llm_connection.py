#!/usr/bin/env python3
"""LLM 连接测试脚本 - 验证模型是否正常工作"""
import asyncio
import os
import sys

# 添加项目根目录到路径
# 脚本: scripts/setup/test_llm_connection.py
# parents[0]=scripts/setup, parents[1]=scripts, parents[2]=项目根
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 加载 .env 文件
from load_env import load_env
load_env()

from domain.ai.services.llm_service import GenerationConfig
from domain.ai.value_objects.prompt import Prompt
from interfaces.api.dependencies import get_llm_service


async def test_llm_connection():
    """测试 LLM 连接"""
    print("=" * 60)
    print("🔍 LLM 连接测试")
    print("=" * 60)

    # 显示当前配置
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    print(f"\n📋 当前配置:")
    print(f"   LLM_PROVIDER: {provider}")
    print(f"   OPENAI_API_KEY: {'已设置' if os.getenv('OPENAI_API_KEY') else '未设置'}")
    print(f"   OPENAI_BASE_URL: {os.getenv('OPENAI_BASE_URL', '(默认)')}")
    print(f"   OPENAI_MODEL: {os.getenv('OPENAI_MODEL', '(默认)')}")
    print(f"   ARK_API_KEY: {'已设置' if os.getenv('ARK_API_KEY') else '未设置'}")
    print(f"   ARK_BASE_URL: {os.getenv('ARK_BASE_URL', '(默认)')}")
    print(f"   ARK_MODEL: {os.getenv('ARK_MODEL', '(默认)')}")

    # 获取 LLM 服务
    print("\n🔌 初始化 LLM 服务...")
    llm_service = get_llm_service()
    provider_name = llm_service.__class__.__name__
    print(f"   使用的 Provider: {provider_name}")

    if "Mock" in provider_name:
        print("\n⚠️  警告: 使用的是 MockProvider，无法真正调用 AI！")
        print("   请确保 .env 中配置了有效的 API Key:")
        print("   - ANTHROPIC_API_KEY 或")
        print("   - OPENAI_API_KEY (配合 ARK_BASE_URL 使用豆包)")
        return False

    # 发送测试请求
    print("\n📤 发送测试请求...")
    prompt = Prompt(
        system="你是一个有帮助的AI助手。",
        user="请回复'连接成功'，不需要其他内容。"
    )

    config = GenerationConfig(
        temperature=0.7,
        max_tokens=100
    )

    try:
        result = await llm_service.generate(prompt, config)
        print(f"\n✅ LLM 连接成功！")
        print(f"   响应内容: {result.content[:200]}{'...' if len(result.content) > 200 else ''}")
        print(f"   输入 tokens: {result.token_usage.input_tokens}")
        print(f"   输出 tokens: {result.token_usage.output_tokens}")
        return True
    except Exception as e:
        print(f"\n❌ LLM 调用失败: {e}")
        return False


async def test_llm_with_json():
    """测试 LLM 生成 JSON 格式响应"""
    print("\n" + "=" * 60)
    print("📋 测试 JSON 格式响应")
    print("=" * 60)

    llm_service = get_llm_service()

    if "Mock" in llm_service.__class__.__name__:
        print("⚠️  跳过: MockProvider 不支持真实调用")
        return False

    prompt = Prompt(
        system="你是一个有帮助的AI助手。请只输出JSON格式，不要有其他内容。",
        user='请用JSON格式回复，包含字段name和greeting，例如: {"name": "测试", "greeting": "你好"}'
    )

    config = GenerationConfig(temperature=0.7, max_tokens=100)

    try:
        result = await llm_service.generate(prompt, config)
        print(f"✅ JSON 测试成功！")
        print(f"   响应: {result.content[:200]}")
        return True
    except Exception as e:
        print(f"❌ JSON 测试失败: {e}")
        return False


if __name__ == "__main__":
    success1 = asyncio.run(test_llm_connection())
    success2 = asyncio.run(test_llm_with_json())

    print("\n" + "=" * 60)
    if success1 and success2:
        print("✅ 所有测试通过！LLM 配置正确。")
        sys.exit(0)
    else:
        print("❌ 部分测试失败，请检查配置。")
        sys.exit(1)
