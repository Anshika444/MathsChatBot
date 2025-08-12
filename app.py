import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import initialize_agent, Tool
# from langchain.callbacks import StreamlitCallbackHandler
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

from dotenv import load_dotenv

## set up the Streamlit app
st.set_page_config(page_title="Text to math problem solver and data search assistance", page_icon=":robot:")
st.title("Text to math problem solver and data search assistance using Google Gemma 2")
groq_api_key=st.sidebar.text_input(label="Enter your Groq API key", type="password")
if not groq_api_key:
    st.info("Please add your groq API Key to continue")
    st.stop()
llm=ChatGroq(model="gemma2-9b-it", groq_api_key=groq_api_key)

## Initialising the tools
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="Useful for when you need to answer questions about current events or general knowledge. Input should be a search query.",
)

## initialise the Math tool
math_chain=LLMMathChain.from_llm(llm=llm)
calculator=Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tool for answering math related questions. Only input mathematical expressions.",
)

prompt='''
You are an agent tasked for solving mathematical problems and searching for data in Wikipedia.
Logically arrive at the explanation of the problem and then solve it and display it point wise.
Question:{question}
Answer:'''

prompt_template=PromptTemplate(
    input_variables=["question"],
    template=prompt
)

## Maths problem tool, combine all the tools into chain
chain=LLMChain(llm=llm, prompt=prompt_template, verbose=True)
reasoning_tool = Tool(
    name="Reasoning",
    func=lambda x: chain.invoke({"question": x}),
    description="A tool for reasoning about the problem and arriving at the solution. Input should be a question."
)

## intialise the agents
assistance_agent=initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)
if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistance", "content":"Hi, I am a Math chatbot who can answer all your maths queries!!!"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])
    
    
## function to generate the responses
def generate_response(user_question):
    response=assistance_agent.invoke({'input':user_question})
    return response

## lets start the interaction
question=st.text_area("Enter your question:")
if st.button("find my answer"):
    if question:
        with st.spinner("Generate response..."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)
            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response = assistance_agent.invoke({"input": question}, callbacks=[st_cb])
            st.session_state.messages.append({'role':'assistance', "content":response})
            st.write("### Response:")
            st.success(response)
    else:
        st.warning("Please enter your question")
