"""
AI-Powered User Research System

This system automatically generates user personas, conducts interviews, 
and synthesizes insights using LangGraph's multi-agent workflow.

Built with:
- Cerebras: Fast LLM inference
- LangGraph: Multi-agent workflow orchestration
"""

import logging
import sys
from typing import Dict, List, TypedDict
import time
import os
from dotenv import load_dotenv

from langchain_cerebras import ChatCerebras
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field, ValidationError

# Load environment variables
load_dotenv()

# Configuration Constants
DEFAULT_NUM_INTERVIEWS = 10
DEFAULT_NUM_QUESTIONS = 5

# ============================================================================
# API Configuration
# ============================================================================

# Configure API Keys
# Note: Please set these in a .env file or as environment variables
# Example:
# CEREBRAS_API_KEY=your-cerebras-api-key
# LANGSMITH_API_KEY=your-langsmith-api-key (optional)

CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "user-research")

# Set environment variables for LangChain/LangSmith
if LANGSMITH_API_KEY:
    os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGSMITH_TRACING"] = LANGSMITH_TRACING
    os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT

# Validate API keys
if not CEREBRAS_API_KEY:
    print("❌ Error: Please configure CEREBRAS_API_KEY in .env file")
    sys.exit(1)

# ============================================================================
# Data Models
# ============================================================================

class Persona(BaseModel):
    """Represents a user persona for interviews"""
    name: str = Field(..., description="Full name of the persona")
    age: int = Field(..., description="Age in years")
    job: str = Field(..., description="Job title or role")
    traits: List[str] = Field(..., description="3-4 personality traits")
    communication_style: str = Field(..., description="How this person communicates")
    background: str = Field(..., description="One background detail shaping their perspective")


class PersonasList(BaseModel):
    """Container for multiple personas"""
    personas: List[Persona] = Field(..., description="List of generated personas")


class Questions(BaseModel):
    """Container for interview questions"""
    questions: List[str] = Field(..., description="List of interview questions")


class InterviewState(TypedDict):
    """State management for the interview workflow"""
    # Configuration inputs
    research_question: str
    target_demographic: str
    num_interviews: int
    num_questions: int
    
    # Generated data
    interview_questions: List[str]
    personas: List[Persona]
    
    # Current interview tracking
    current_persona_index: int
    current_question_index: int
    current_interview_history: List[Dict]
    
    # Results storage
    all_interviews: List[Dict]
    synthesis: str


# ============================================================================
# LLM Setup
# ============================================================================

# Initialize Cerebras LLM
llm = ChatCerebras(
    model="llama3.3-70b",
    temperature=0.7,
    max_tokens=800,
    api_key=CEREBRAS_API_KEY
)

# System prompt for consistent responses
system_prompt = """You are a helpful assistant. Provide a direct, clear response without showing your thinking process. Respond directly without using <think> tags or showing internal reasoning."""


def ask_ai(prompt: str) -> str:
    """Send prompt to Cerebras AI and return response"""
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ])
    return response.content


# ============================================================================
# Workflow Nodes
# ============================================================================

def configuration_node(state: InterviewState) -> Dict:
    """Get user inputs and generate interview questions"""
    print(f"\n🔧 Configuring research: {state['research_question']}")
    print(f"📊 Planning {DEFAULT_NUM_INTERVIEWS} interviews with {DEFAULT_NUM_QUESTIONS} questions each")
    
    question_gen_prompt = f"""Generate exactly {DEFAULT_NUM_QUESTIONS} interview questions about: {state['research_question']}.

Requirements:
- Each question must be open-ended (not yes/no)
- Keep questions conversational and clear
- One question per line
- No numbering, bullets, or extra formatting

Topic: {state['research_question']}"""
    
    structured_llm = llm.with_structured_output(Questions)
    questions_response = structured_llm.invoke(question_gen_prompt)
    
    if questions_response is None or not hasattr(questions_response, 'questions'):
        print("❌ Failed to generate questions, using fallback questions")
        questions = [
            "What are your thoughts on this topic?",
            "How do you typically approach this situation?",
            "What challenges have you faced in this area?",
            "What would you like to see improved?",
            "What advice would you give to others?"
        ]
    else:
        questions = questions_response.questions
    
    print(f"✅ Generated {len(questions)} questions")
    
    return {
        "num_questions": DEFAULT_NUM_QUESTIONS,
        "num_interviews": DEFAULT_NUM_INTERVIEWS,
        "interview_questions": questions
    }


def persona_generation_node(state: InterviewState) -> Dict:
    """Create diverse user profiles matching the target demographic"""
    num_personas = state['num_interviews']
    demographic = state['target_demographic']
    max_retries = 5
    
    print(f"\n👥 Creating {state['num_interviews']} personas...")
    
    persona_prompt = (
        f"Generate exactly {num_personas} unique personas for an interview. "
        f"Each should belong to the target demographic: {demographic}. "
        "Make them diverse and realistic."
    )
    
    structured_llm = llm.with_structured_output(PersonasList)
    
    for attempt in range(max_retries):
        try:
            raw_output = structured_llm.invoke([{
                "role": "user",
                "content": persona_prompt
            }])
            
            if raw_output is None:
                raise ValueError("LLM returned None")
            
            validated = PersonasList.model_validate(raw_output)
            
            if len(validated.personas) != num_personas:
                raise ValueError(f"Expected {num_personas} personas, got {len(validated.personas)}")
            
            personas = validated.personas
            for i, p in enumerate(personas):
                print(f"✅ Persona {i+1}: {p.name}, {p.age}, {p.job}")
            
            return {
                "personas": personas,
                "current_persona_index": 0,
                "current_question_index": 0,
                "all_interviews": []
            }
        
        except (ValidationError, ValueError, TypeError) as e:
            print(f"❌ Attempt {attempt+1} failed: {e}")
            if attempt == max_retries - 1:
                raise RuntimeError(f"❗️Failed after {max_retries} attempts")


def interview_node(state: InterviewState) -> Dict:
    """Conduct interview with current persona"""
    persona = state['personas'][state['current_persona_index']]
    question = state['interview_questions'][state['current_question_index']]
    
    print(f"\n💬 Interview {state['current_persona_index'] + 1}/{len(state['personas'])} - {persona.name}")
    print(f"Q{state['current_question_index'] + 1}: {question}")
    
    # Generate response as this persona with detailed character context
    interview_prompt = f"""You are {persona.name}, a {persona.age}-year-old {persona.job} who is {', '.join(persona.traits)}.
Your communication style: {persona.communication_style}
Background: {persona.background}

Answer the following question in 2-3 sentences:

Question: {question}

Answer as {persona.name} in your own authentic voice. Be brief but creative and unique, and make each answer conversational.
BE REALISTIC – do not be overly optimistic. Mimic real human behavior based on your persona, and give honest answers."""
    
    answer = ask_ai(interview_prompt)
    print(f"A: {answer}")
    
    # Update state with interview history
    history = state.get('current_interview_history', []) + [{
        "question": question,
        "answer": answer
    }]
    
    # Check if this interview is complete
    if state['current_question_index'] + 1 >= len(state['interview_questions']):
        # Interview complete - save it and move to next persona
        return {
            "all_interviews": state['all_interviews'] + [{
                'persona': persona,
                'responses': history
            }],
            "current_interview_history": [],
            "current_question_index": 0,
            "current_persona_index": state['current_persona_index'] + 1
        }
    
    # Continue with next question for same persona
    return {
        "current_interview_history": history,
        "current_question_index": state['current_question_index'] + 1
    }


def synthesis_node(state: InterviewState) -> Dict:
    """Analyze all completed interviews and generate actionable insights"""
    print("\n🧠 Analyzing all interviews...")
    
    # Compile all responses in a structured format
    interview_summary = f"Research Question: {state['research_question']}\n"
    interview_summary += f"Target Demographic: {state['target_demographic']}\n"
    interview_summary += f"Number of Interviews: {len(state['all_interviews'])}\n\n"
    
    for i, interview in enumerate(state['all_interviews'], 1):
        p = interview['persona']
        interview_summary += f"Interview {i} - {p.name} ({p.age}, {p.job}):\n"
        interview_summary += f"Persona Traits: {', '.join(p.traits)}\n"
        for j, qa in enumerate(interview['responses'], 1):
            interview_summary += f"Q{j}: {qa['question']}\n"
            interview_summary += f"A{j}: {qa['answer']}\n"
        interview_summary += "\n"
    
    synthesis_prompt = f"""Analyze these {len(state['all_interviews'])} user interviews about "{state['research_question']}" among {state['target_demographic']} and provide a concise yet comprehensive analysis:

1. KEY THEMES: What patterns and common themes emerged across all interviews? Look for similarities in responses, shared concerns, and recurring topics.

2. DIVERSE PERSPECTIVES: What different viewpoints or unique insights did different personas provide? Highlight contrasting opinions or approaches.

3. PAIN POINTS & OPPORTUNITIES: What challenges, frustrations, or unmet needs were identified? What opportunities for improvement emerged?

4. ACTIONABLE RECOMMENDATIONS: Based on these insights, what specific actions should be taken? Provide concrete, implementable suggestions.

Keep the analysis thorough but well-organized and actionable.

Interview Data:
{interview_summary}
"""
    
    try:
        synthesis = ask_ai(synthesis_prompt)
    except Exception as e:
        synthesis = f"Error during synthesis: {e}\n\nRaw interview data available for manual analysis."
    
    # Display results with better formatting
    print("\n" + "="*60)
    print("🎯 COMPREHENSIVE RESEARCH INSIGHTS")
    print("="*60)
    print(f"Research Topic: {state['research_question']}")
    print(f"Target Demographic: {state['target_demographic']}")
    print(f"Interviews Conducted: {len(state['all_interviews'])}")
    print("="*60)
    print("\n" + synthesis)
    print("\n" + "="*60)
    
    return {"synthesis": synthesis}


# ============================================================================
# Routing Logic
# ============================================================================

def interview_router(state: InterviewState) -> str:
    """Route between continuing interviews or ending"""
    if state['current_persona_index'] >= len(state['personas']):
        return "synthesize"
    else:
        return "interview"


# ============================================================================
# Workflow Construction
# ============================================================================

def build_interview_workflow():
    """Build the complete interview workflow graph"""
    workflow = StateGraph(InterviewState)
    
    # Add all our specialized nodes
    workflow.add_node("config", configuration_node)
    workflow.add_node("personas", persona_generation_node)
    workflow.add_node("interview", interview_node)
    workflow.add_node("synthesize", synthesis_node)
    
    # Define the workflow connections
    workflow.set_entry_point("config")
    workflow.add_edge("config", "personas")
    workflow.add_edge("personas", "interview")
    
    # Conditional routing after interview
    workflow.add_conditional_edges(
        "interview",
        interview_router,
        {
            "interview": "interview",  # Continue with next interview
            "synthesize": "synthesize"  # All interviews complete
        }
    )
    
    workflow.add_edge("synthesize", END)
    
    return workflow.compile()


# ============================================================================
# Main Execution
# ============================================================================

def run_research_system():
    """Execute the complete LangGraph research workflow"""
    
    print("\n" + "="*60)
    print("🔬 AI-POWERED USER RESEARCH SYSTEM")
    print("="*60)
    
    research_question = input("\nWhat research question would you like to explore? ")
    target_demographic = input("What kinds of users would you like to interview? ")
    
    print("\n✅ Building workflow...")
    workflow = build_interview_workflow()
    
    # Display workflow visualization (optional, requires graphviz)
    try:
        workflow.get_graph().print_ascii()
    except Exception:
        pass  # Skip visualization if dependencies not available
    
    start_time = time.time()
    
    # Execute the workflow with increased recursion limit
    result = workflow.invoke({
        "research_question": research_question,
        "target_demographic": target_demographic,
        "num_interviews": DEFAULT_NUM_INTERVIEWS,
        "num_questions": DEFAULT_NUM_QUESTIONS,
        "current_persona_index": 0,
        "current_question_index": 0,
        "current_interview_history": [],
        "all_interviews": [],
        "personas": [],
        "interview_questions": [],
        "synthesis": ""
    }, config={"recursion_limit": 100})
    
    elapsed_time = time.time() - start_time
    
    print(f"\n✅ Research complete in {elapsed_time:.1f} seconds!")
    print(f"📊 Total interviews conducted: {len(result['all_interviews'])}")
    print(f"🎯 Insights generated: {len(result['synthesis'])} characters")
    
    return result


if __name__ == "__main__":
    print("✅ AI User Research System Ready")
    print(f"📊 Default Configuration: {DEFAULT_NUM_INTERVIEWS} interviews, {DEFAULT_NUM_QUESTIONS} questions each")
    print("\nStarting research workflow...\n")
    
    try:
        result = run_research_system()
        print("\n✅ Research workflow completed successfully!")
    except KeyboardInterrupt:
        print("\n\n❌ Research interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during research: {e}")
        sys.exit(1)
