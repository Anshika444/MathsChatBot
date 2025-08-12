Math Problem Solver & Data Search Assistant
A lightweight Streamlit application that combines the Groq API (Google Gemma 2 model) with Wikipedia search to answer math problems and fetch general knowledge data - all in a conversational chatbot style.

✨ Features
Math Problem Solving
Handles arithmetic, algebra, and other mathematical expressions.
Breaks down reasoning step-by-step.
Wikipedia Search
Looks up information on current events, history, science, and more.
Conversational Interface
Keeps track of the chat history so you can ask follow-up questions.
Groq API + Gemma 2 Model
Fast inference using the gemma2-9b-it model.

📦 Installation
Clone this repository
Create a virtual environment & activate it

bash
Copy
Edit
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
Install dependencies
bash
Copy
Edit
pip install -r requirements.txt
Set up environment variables
Create a .env file in the project root and add your Groq API key:

env
Copy
Edit
GROQ_API_KEY=your_api_key_here
🚀 Running the App
bash
Copy
Edit
streamlit run app.py
Enter your Groq API key in the sidebar.

Type your question in the text box (math or general knowledge).

Hit "Find my answer" and watch the bot respond.

🛠 Tech Stack
Python
Streamlit – Frontend interface
LangChain – Tool orchestration
Groq API – Model inference (gemma2-9b-it)
Wikipedia API Wrapper – Data lookup
