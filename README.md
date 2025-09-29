# 🔬 AI-Powered User Research System

An automated user research system that generates user personas, conducts interviews, and synthesizes insights using LangGraph's multi-agent workflow powered by Cerebras.

## ✨ Features

- **🤖 Automated Persona Generation**: Creates diverse, realistic user personas matching your target demographic
- **💬 AI-Powered Interviews**: Conducts in-depth interviews with each persona automatically
- **🧠 Intelligent Synthesis**: Analyzes all interview data and generates actionable insights
- **⚡ Fast Execution**: Completes 10 interviews in under 60 seconds using Cerebras
- **📊 Multi-Agent Workflow**: Uses LangGraph to orchestrate specialized agents for each task

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Cerebras API key ([Get started for free](https://cloud.cerebras.ai))
- (Optional) LangSmith API key for tracing ([Sign up here](https://smith.langchain.com))

### Installation

1. **Clone the repository**:
```bash
cd cerebras_user_research
```

2. **Create and activate a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Configure API keys**:
```bash
cp .env.example .env
# Edit .env and add your API keys
```

Your `.env` file should look like:
```bash
CEREBRAS_API_KEY=your-cerebras-api-key
LANGSMITH_API_KEY=your-langsmith-api-key  # Optional
LANGSMITH_TRACING=true  # Optional
LANGSMITH_PROJECT=user-research  # Optional
```

### Usage

Run the research system:
```bash
python src/user_research.py
```

You'll be prompted to enter:
1. **Research question**: What you want to learn (e.g., "How do people use AI coding assistants?")
2. **Target demographic**: Who you want to interview (e.g., "Software developers")

The system will then:
- Generate interview questions
- Create diverse user personas
- Conduct interviews with each persona
- Synthesize insights and recommendations

## 📋 Configuration

Edit the constants in `src/user_research.py`:

```python
DEFAULT_NUM_INTERVIEWS = 10  # Number of personas to interview
DEFAULT_NUM_QUESTIONS = 5    # Questions per interview
```

## 🏗️ Architecture

The system uses a multi-agent workflow with specialized nodes:

1. **Configuration Node**: Generates interview questions based on research topic
2. **Persona Generation Node**: Creates diverse user personas
3. **Interview Node**: Conducts Q&A with each persona
4. **Synthesis Node**: Analyzes results and generates insights
5. **Router**: Controls workflow between nodes

```
config → personas → interview → interview → ... → synthesize → END
                        ↑           ↓
                        └───────────┘
```

## 🧪 Example Output

```
🎯 COMPREHENSIVE RESEARCH INSIGHTS
============================================================
Research Topic: How do developers use AI coding assistants?
Target Demographic: Software developers
Interviews Conducted: 10
============================================================

KEY THEMES:
- Developers use AI assistants primarily for boilerplate code...
- Code review and debugging are highly valued features...

DIVERSE PERSPECTIVES:
- Senior developers value code explanation features...
- Junior developers rely more on code generation...

PAIN POINTS & OPPORTUNITIES:
- Context awareness needs improvement...
- Better integration with existing tools desired...

ACTIONABLE RECOMMENDATIONS:
1. Improve context window handling...
2. Add more language-specific features...
============================================================
```

## 🛠️ Development

### Project Structure

```
cerebras_user_research/
├── src/
│   └── user_research.py      # Main application
├── tests/
│   ├── __init__.py
│   └── test_user_research.py # Unit tests
├── resources/
│   └── automate-user-research.ipynb  # Original notebook
├── context/
│   └── (sample data files)
├── requirements.txt
├── setup.py
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/
flake8 src/
```

## 📚 Technologies Used

- **[Cerebras](https://cerebras.ai)**: Ultra-fast LLM inference
- **[LangGraph](https://langchain-ai.github.io/langgraph/)**: Multi-agent workflow orchestration
- **[LangChain](https://langchain.com)**: LLM application framework
- **[Pydantic](https://pydantic.dev)**: Data validation

## 🤝 Support

- [Cerebras Discord](https://cerebras.ai/discord)
- [LangChain Documentation](https://python.langchain.com)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

Built with ❤️ using Cerebras and LangGraph
