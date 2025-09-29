"""
Unit tests for AI-Powered User Research System
"""

import pytest
from typing import Dict, List
from src.user_research import (
    Persona,
    PersonasList,
    Questions,
    InterviewState,
    ask_ai,
    configuration_node,
    persona_generation_node,
    interview_router
)


def test_persona_model():
    """Test Persona data model"""
    persona = Persona(
        name="Test User",
        age=30,
        job="Software Developer",
        traits=["analytical", "curious", "detail-oriented"],
        communication_style="direct and technical",
        background="10 years of coding experience"
    )
    assert persona.name == "Test User"
    assert persona.age == 30
    assert len(persona.traits) == 3


def test_personas_list_model():
    """Test PersonasList data model"""
    persona1 = Persona(
        name="User 1",
        age=25,
        job="Designer",
        traits=["creative", "empathetic"],
        communication_style="visual and expressive",
        background="Art school graduate"
    )
    
    personas_list = PersonasList(personas=[persona1])
    assert len(personas_list.personas) == 1
    assert personas_list.personas[0].name == "User 1"


def test_questions_model():
    """Test Questions data model"""
    questions = Questions(questions=[
        "What is your experience with AI tools?",
        "How do you use them in your workflow?",
        "What improvements would you suggest?"
    ])
    assert len(questions.questions) == 3


def test_interview_router_continue():
    """Test interview router when interviews should continue"""
    state = {
        "current_persona_index": 2,
        "personas": [None, None, None, None, None]  # 5 personas
    }
    result = interview_router(state)
    assert result == "interview"


def test_interview_router_synthesize():
    """Test interview router when all interviews are complete"""
    state = {
        "current_persona_index": 5,
        "personas": [None, None, None, None, None]  # 5 personas
    }
    result = interview_router(state)
    assert result == "synthesize"


# Note: Integration tests requiring API calls should use mock objects
# or be run separately with proper API key configuration

if __name__ == "__main__":
    pytest.main([__file__])
