from openai import OpenAI

# 将配置信息填入这里
client = OpenAI(
    api_key="sk-c9zeHTpv3mhp0a7z0XVwQy34rzGEufTf7MEwnnIVDAbwu3cU",
    base_url="https://api.vectorengine.cn/v1" # 注意通常需要带上 /v1
)

try:
    response = client.chat.completions.create(
        model="claude-sonnet-4-6", 
        messages=[
            {"role": "user", "content": "你好，这是一条测试消息。回复我你是哪个模型（返回具体型号）？"}
        ]
    )
    print("✅ 连接成功！模型回复：")
    print(response.choices[0].message.content)
except Exception as e:
    print("❌ 连接失败，错误信息：")
    print(e)