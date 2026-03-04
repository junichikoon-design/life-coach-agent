import dotenv

dotenv.load_dotenv()

import asyncio
import streamlit as st
from openai import OpenAI
import base64
from agents import (
    Agent,
    Runner,
    SQLiteSession,
    WebSearchTool,
    FileSearchTool,
    ImageGenerationTool,
    CodeInterpreterTool,
    HostedMCPTool,
)
from agents.mcp.server import MCPServerStdio

client = OpenAI()

VECTORE_STORE_ID = "vs_693d2b8c26f4819196e8846f0d25b81e"

# streamlit이 매번 처음부터 작동해도 메모리가 초기화되지 않도록 session_state 안에 넣어두기
# session_state 안에 key 값은 한번 정의되면 초기화되지 않음 (이미 전에 실행했으니까)
if "session" not in st.session_state:
    st.session_state["session"] = SQLiteSession(
        "chat-history",
        "chat-gpt-clone-memory.db",
    )

# 몇번 정의해도 값 자체는 바뀌지 않는다
session = st.session_state["session"]


# 메모리에 기록된 대화 내역 출력하기
async def paint_history():
    messages = await session.get_items()

    for message in messages:
        if "role" in message:
            with st.chat_message(message["role"]):
                # message의 role에 따라 assistant 또는 user 이모지 적용
                if message["role"] == "user":
                    # role이 user면
                    content = message["content"]
                    if isinstance(content, str):
                        # isinstance : 객체가 특정 타입인지 아닌지 구분
                        st.write(content)
                    else:
                        for part in content:
                            # content가 여러개일 수 있으므로
                            if "image_url" in part:
                                st.image(part["image_url"])
                    # content의 내용 가져오기
                else:
                    # role이 assistant면
                    if message["type"] == "message":
                        # type이 message일 경우
                        st.write(message["content"][0]["text"].replace("$", "\$"))
                        # content의 0번째 인덱스의 text 값 불러오기
        if "type" in message:
            if message["type"] == "web_search_call":
                with st.chat_message("ai"):
                    st.write("🔎 searched the web")
            elif message["type"] == "file_search_call":
                with st.chat_message("ai"):
                    st.write("🗂️ searched your files")
            elif message["type"] == "image_generation_call":
                image = base64.b64decode(message["result"])
                with st.chat_message("ai"):
                    st.image(image)
            elif message["type"] == "code_interpreter_call":
                with st.chat_message("ai"):
                    st.code(message["code"])
            elif message["type"] == "mcp_list_tools":
                with st.chat_message("ai"):
                    st.write(f"Listed {message['server_label']}'s tools")
            elif message["type"] == "mcp_call":
                with st.chat_message("ai"):
                    st.write(f"Called {message['server_label']}'s {message['name']} with args {message['arguments']}")


asyncio.run(paint_history())


# 이벤트에 따른 문자와 상태값 처리하는 함수
# event type에 따라 하나 하나 elif로 처리할 경우 너무 길어짐
# st.status와 현재 진행 중인 이벤트의 타입을 받아서 타입 값에 따라 매핑된 문구와 아이콘으로 업데이트하는 함수
def update_status(status_container, event):

    status_message = {
        "response.web_search_call.completed": ("✅ Web search completed.", "complete"),
        "response.web_search_call.in_progress": ("🔎 Starting Web search.", "running"),
        "response.web_search_call.searching": ("🔎 Web search in progress.", "running"),
        "response.file_search_call.completed": (
            "✅ File search completed.",
            "complete",
        ),
        "response.file_search_call.in_progress": ("🗂️ Starting File search.", "running"),
        "response.file_search_call.searching": (
            "🗂️ File search in progress.",
            "running",
        ),
        "response.completed": (" ", "complete"),
        "response.image_generation_call.generating": (
            "🖌️ Drawing an image...",
            "running",
        ),
        "response.image_generation_call.in_progress": (
            "🖌️ Drawing an image...",
            "running",
        ),
        "response.code_interpreter_call_code.done": ("🤖 Ran code.", "complete"),
        "response.code_interpreter_call.completed": ("🤖 Ran code.", "complete"),
        "response.code_interpreter_call.in_progress": ("🤖 Running code...", "ruuning"),
        "response.code_interpreter_call.interpreting": (
            "🤖 Running code...",
            "running",
        ),
        "response.mcp_call.completed": (
            "⚒️ Called MCP tool",
            "complete",
        ),
        "response.mcp_call.failed": (
            "⚒️ Error calling MCP tool",
            "complete",
        ),
        "response.mcp_call.in_progress": (
            "⚒️ Calling MCP tool...",
            "running",
        ),
        "response.mcp_list_tools.completed": (
            "⚒️ Listed MCP tools",
            "complete",
        ),
        "response.mcp_list_tools.failed": (
            "⚒️ Error listing MCP tools",
            "complete",
        ),
        "response.mcp_list_tools.in_progress": (
            "⚒️ Listing MCP tools",
            "running",
        ),
    }

    if event in status_message:
        label, state = status_message[event]
        status_container.update(label=label, state=state)


async def run_agent(message):

    yfinance_server = MCPServerStdio(
        # 연결할 서버 
        params={
            "command":"uvx",
            # 서버를 시작해서 계속 돌아가게 해두고 agent를 만들때 서버를 전달해줘야 함
            # => agent의 캐싱을 멈춰야 하므로 st.session_state에서 계속 초기화 후 진행하도록
            "args": ["mcp-yahoo-finance"]
        },
        cache_tools_list=True,
        # Tool 목록이 처음 조회될 때 캐시할 수 있게 해줌 -> tool이 변하지 않는 한 캐시가 유지됨
    )
    # 연결 서버 만들기
    # 여러 서버 만들고 사용 가능

    timezone_server = MCPServerStdio(
        params={
            "command": "uvx",
            "args": ["mcp-server-time", "--local-timezone=America/New_York"]
        }
    )

    async with yfinance_server, timezone_server:
        # 서버를 with 문으로 넣고 agent에서 사용

        agent = Agent(
            mcp_servers=[
                yfinance_server,
                timezone_server],
            name="ChatGPT Clone",
            instructions="""
            You are a helpful assistant.

            You have access to the following tools:
                - Web search Tool : Use this when the user asks a questions that isn't in your training data. Use this tool when the users asks about current or future events, when you think you don't know the answer, try searching for it in the web first.
                - File Search Tool: Use this tool when the user asks a question about facts related to themselves. Or when they ask questions about specific files.
                - Code Interpreter Tool: Use this tool when you need to write and run code to answer the user's question.
            """,
            tools=[
                WebSearchTool(),
                FileSearchTool(
                    vector_store_ids=[VECTORE_STORE_ID],
                    max_num_results=3,
                ),
                ImageGenerationTool(
                    tool_config={
                        "type": "image_generation",
                        # 선택지 하나지만 필수
                        "quality": "low",
                        # 비싸니까 low
                        "output_format": "jpeg",
                        # 출력 파일 형태
                        "moderation": "low",
                        # 부적절 컨텐츠 필터링 강도
                        "partial_images": 1,
                        # 이미지 생성 중일 때 부분 이미지 출력
                    }
                ),
                CodeInterpreterTool(
                    tool_config={
                        "type": "code_interpreter",
                        "container": {
                            "type": "auto",
                            # file_ids 파라미터 : 모델이 코드 작성할 때 전에 업로드한 file_id에 접근 가능하게 함
                        },
                    }
                ),
                HostedMCPTool(
                    tool_config={
                        "server_url": "https://mcp.context7.com/mcp",
                        "type": "mcp",
                        "server_label": "Context7",
                        "server_description": "Use this to get the docs from software projects.",
                        "require_approval": "never",
                        # always : mcp 서버 쓸때마다 허락받음 (<-> never)
                    }
                ),
            ],
        )

    # 아래는 스트림 없이 출력 희망 시 (한 token씩 출력되지 않고 한번에 출력됨)
    # stream = await Runner.run(agent, message, session=session)

    # with st.chat_message("ai"):
    #     st.write(stream.final_output)

    # 아래는 한 token씩 출력 희망 시
        with st.chat_message("ai"):
            status_container = st.status("⌛", expanded=False)
            code_placeholder = st.empty()
            image_placeholder = st.empty()
            text_placeholder = st.empty()

            st.session_state["code_placeholder"] = code_placeholder
            st.session_state["image_placeholder"] = image_placeholder
            st.session_state["text_placeholder"] = text_placeholder

            response = ""
            code_response = ""
            stream = Runner.run_streamed(agent, message, session=session)

            async for event in stream.stream_events():
                if event.type == "raw_response_event":

                    update_status(status_container, event.data.type)

                    if event.data.type == "response.output_text.delta":
                        response += event.data.delta
                        text_placeholder.write(response.replace("$", "\$"))

                    if event.data.type == "response.code_interpreter_call_code.delta":
                        code_response += event.data.delta
                        code_placeholder.code(code_response)

                    elif event.data.type == "response.image_generation_call.partial_image":
                        image = base64.b64decode(event.data.partial_image_b64)
                        image_placeholder.image(image)


prompt = st.chat_input(
    "Write a message for your assistant",
    accept_file=True,
    file_type=["txt", "jpg", "jpeg", "png"],
)

if prompt:

    if "code_placeholder" in st.session_state:
        st.session_state["code_placeholder"].empty()
    if "image_placeholder" in st.session_state:
        st.session_state["image_placeholder"].empty()
    if "text_placeholder" in st.session_state:
        st.session_state["text_placeholder"].empty()

    # 파일과 텍스트를 프롬프트로 동시에 입력할 경우, 파일 업로드 먼저 확인해야 하므로 for문 사용
    for file in prompt.files:
        # 파일 없음 넘어감
        if file.type.startswith("text/"):
            # 이후에 이미지 형태로 올렸을 때 그 이미지에 대해 질문할 수 있도록 파일 형식 확인 필요
            with st.chat_message("ai"):
                with st.status("⌛ Uploading file...") as status:
                    # OpenAI에 파일 업로드 후 file_id 발급
                    uploaded_file = client.files.create(
                        file=(file.name, file.getvalue()),
                        # file.name과 getvalue(실제 저장데이터)는 streamlit에만 있는 기능 (uploadedFile)
                        # file parameter의 요구되는 형태 : (filename, bytes) 튜플
                        purpose="user_data",
                        # 업로드 파일의 목적
                        # user_data : 사용자가 업로드한 일반 데이터 (assistant가 읽고 참고하는 자료)
                    )
                    # file_id를 vector_stores에 등록 -> assistant가 vector_store_id 기준으로만 검색하게끔
                    status.update(label="⌛ Indexing file into vector store...")
                    client.vector_stores.files.create(
                        vector_store_id=VECTORE_STORE_ID, file_id=uploaded_file.id
                    )
                    status.update(label="✅ File uploaded", state="complete")

        elif file.type.startswith("image/"):
            with st.status("⌛ Uploading image...") as status:
                file_bytes = file.getvalue()
                # 파일의 실제 저장된 byte 데이터를 담기
                base64_data = base64.b64encode(file_bytes).decode("utf-8")
                # bytes 데이터 얻기 -> base64로 인코딩 -> utf-8식에 따라 string으로 되돌려 놓기
                # base64로 인코딩 후 다시 bytes로 디코딩 X
                data_uri = f"data:{file.type};base64,{base64_data}"
                # 위에 이미 인코딩했지만 chatgpt를 위한 uri도 만들어야 함
                # uri : 특정 자원을 유일하게 식별하기 위한 문자열(이 데이터가 뭔지 설명까지 포함한 전달 형식)
                # base64 인코딩 데이터만 넘기면 무슨 데이터인지 정보가 없으므로 gpt를 위한 컨텍스트 (아니면 gpt가 모름)
                asyncio.run(
                    session.add_items(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_image",
                                        "detail": "auto",
                                        "image_url": data_uri,
                                    }
                                ],
                            }
                        ]
                    )
                )
                # memory에 저장
                status.update(label="✅ image uploaded", state="complete")
            with st.chat_message("human"):
                st.image(data_uri)
                # 유저가 올린 이미지 출력

    if prompt.text:
        with st.chat_message("human"):
            st.write(prompt.text)
            # 데이터 입력할 때 마다 prompt 가 초기화되므로 바뀐 메시지로 출력됨
        asyncio.run(run_agent(prompt.text))


with st.sidebar:
    reset = st.button("reset memory")
    # button은 클릭하면 true 값으로 변경됨
    if reset:
        asyncio.run(session.clear_session())
    st.write(asyncio.run(session.get_items()))
    # SQLiteSession이 비동기함수라 코루틴 객체로 생성되므로 await 사용 필요
    # 근데 async 함수 밖이라 await을 쓸 수 없어서 asyncio 패키지 사용 필요
