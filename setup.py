"""
Setup script for AI-Powered User Research System
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="cerebras-user-research",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="AI-powered user research system using Cerebras and LangGraph",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/cerebras-user-research",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Application Frameworks",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "langchain>=0.3.0",
        "langgraph>=0.6.0",
        "langchain-openai>=0.3.0",
        "cerebras-cloud-sdk>=1.0.0",
        "langchain-cerebras>=0.5.0",
        "pydantic>=2.7.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "pytest-asyncio>=0.23.0",
            "black>=24.0.0",
            "flake8>=7.0.0",
        ],
        "viz": [
            "graphviz>=0.20.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "user-research=src.user_research:run_research_system",
        ],
    },
)
