"""
Conversational AI Layer for Audio Analysis
Integrates Gemini AI to provide intelligent conversation about audio predictions.
"""

import google.generativeai as genai
import streamlit as st
from typing import Dict, List, Optional
import json

class AudioAnalysisChat:
    """
    Conversational AI assistant for audio analysis results.
    Uses Gemini to provide intelligent explanations and answers about audio predictions.
    """
    
    def __init__(self, api_key: str):
        """Initialize the chat system with Gemini API"""
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')
        self.chat_session = None
        self.context_data = {}
        
    def initialize_context(self, 
                          predictions: Dict, 
                          risk_assessment: Dict, 
                          audio_info: Dict,
                          model_info: Dict):
        """Set up conversation context with current analysis results"""
        
        self.context_data = {
            "predictions": predictions,
            "risk_assessment": risk_assessment, 
            "audio_info": audio_info,
            "model_info": model_info
        }
        
        # Create system prompt with current analysis
        system_prompt = f"""
You are an intelligent audio analysis assistant. You help users understand environmental sound classification results from a CNN model trained on UrbanSound8K dataset.

CURRENT ANALYSIS CONTEXT:
- Audio File: {audio_info.get('filename', 'uploaded audio')}
- Duration: {audio_info.get('duration', '4.0')} seconds
- Model Accuracy: {model_info.get('macro_f1', 'N/A')} macro-F1

TOP PREDICTIONS:
{self._format_predictions_for_prompt(predictions)}

SAFETY ASSESSMENT:
- Status: {risk_assessment.get('badge_text', 'Unknown')}
- Threshold Used: {risk_assessment.get('threshold_used', 0.6)}
- Detected Risks: {', '.join([f"{r[0]}({r[1]:.1%})" for r in risk_assessment.get('detected_risks', [])])}

INSTRUCTIONS:
- Provide conversational, helpful explanations about the audio analysis
- Explain technical concepts in accessible language
- Offer safety advice when appropriate
- Answer questions about the predictions, model, or audio characteristics
- Be concise but informative
- Use emojis appropriately to make responses engaging
- If asked about specific sounds, refer to the actual predictions above

AVAILABLE CLASSES: air_conditioner, car_horn, children_playing, dog_bark, drilling, engine_idling, gun_shot, jackhammer, siren, street_music

Remember: You are discussing THIS specific audio file's analysis results. Always reference the actual predictions and safety assessment provided above.
"""
        
        # Start new chat session with context
        self.chat_session = self.model.start_chat(history=[])
        
        # Send system context (Gemini will use this as conversation context)
        self.chat_session.send_message(system_prompt)
        
    def _format_predictions_for_prompt(self, predictions: Dict) -> str:
        """Format predictions for the AI prompt"""
        if not predictions:
            return "No predictions available"
            
        formatted = []
        for i, pred in enumerate(predictions.get('top_predictions', [])[:3]):
            formatted.append(f"{i+1}. {pred['class']}: {pred['percentage']:.1f}%")
        return "\n".join(formatted)
    
    def get_welcome_message(self) -> str:
        """Generate a contextual welcome message based on analysis"""
        if not self.context_data:
            return "Hi! Upload an audio file and I'll help you understand the analysis results! 🎵"
        
        risk = self.context_data.get('risk_assessment', {})
        top_pred = self.context_data.get('predictions', {}).get('top_predictions', [])
        
        if top_pred:
            top_class = top_pred[0]['class']
            confidence = top_pred[0]['percentage']
            
            if risk.get('is_unsafe', False):
                return f"⚠️ I've analyzed your audio and detected **{top_class}** with {confidence:.1f}% confidence. This is flagged as potentially unsafe. Would you like me to explain what this means or provide safety recommendations?"
            else:
                return f"✅ Great! I've analyzed your audio and identified it as **{top_class}** with {confidence:.1f}% confidence. The sound appears to be safe. Feel free to ask me anything about this analysis!"
        else:
            return "🤔 I've processed your audio but couldn't generate clear predictions. Ask me anything about the analysis!"
    
    def chat(self, user_message: str) -> str:
        """Send user message and get AI response"""
        if not self.chat_session:
            return "Please upload an audio file first so I can provide relevant analysis insights! 🎵"
        
        try:
            # Add current context reminder to user message
            contextual_message = f"""
User question: {user_message}

Remember to answer based on the current audio analysis context provided earlier. Reference the specific predictions, safety assessment, and audio characteristics for this file.
"""
            
            response = self.chat_session.send_message(contextual_message)
            return response.text
            
        except Exception as e:
            return f"Sorry, I encountered an error: {str(e)}. Please try rephrasing your question! 😅"
    
    def get_suggested_questions(self) -> List[str]:
        """Get context-aware suggested questions"""
        if not self.context_data:
            return [
                "How does the audio classification work?",
                "What classes can the model detect?", 
                "How accurate is this model?"
            ]
        
        risk = self.context_data.get('risk_assessment', {})
        top_pred = self.context_data.get('predictions', {}).get('top_predictions', [])
        
        suggestions = []
        
        if top_pred:
            top_class = top_pred[0]['class']
            suggestions.append(f"Tell me more about {top_class} sounds")
            suggestions.append(f"Why did the model predict {top_class}?")
        
        if risk.get('is_unsafe', False):
            suggestions.extend([
                "What makes this sound unsafe?",
                "What should I do if I hear this sound?",
                "How can I adjust the safety threshold?"
            ])
        else:
            suggestions.extend([
                "How confident is this prediction?",
                "What other sounds are similar to this?",
                "Could this prediction be wrong?"
            ])
        
        suggestions.extend([
            "How does the mel-spectrogram work?",
            "What's the difference between the top predictions?",
            "How was this model trained?"
        ])
        
        return suggestions[:6]  # Limit to 6 suggestions

def add_chat_interface(predictions_data: Dict, 
                      risk_data: Dict, 
                      audio_info: Dict,
                      model_info: Dict,
                      api_key: str):
    """
    Add conversational chat interface to Streamlit app.
    Call this function in your main Streamlit app after analysis.
    """
    
    # Initialize chat system in session state
    if 'chat_system' not in st.session_state:
        st.session_state.chat_system = AudioAnalysisChat(api_key)
    
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    
    # Update context when new analysis is done
    if 'last_analysis_hash' not in st.session_state or st.session_state.get('analysis_updated', False):
        st.session_state.chat_system.initialize_context(
            predictions_data, risk_data, audio_info, model_info
        )
        
        # Clear previous messages and add welcome
        st.session_state.chat_messages = []
        welcome = st.session_state.chat_system.get_welcome_message()
        st.session_state.chat_messages.append({"role": "assistant", "content": welcome})
        
        # Reset flag
        st.session_state.analysis_updated = False
    
    # Chat Interface
    st.header("💬 AI Analysis Assistant")
    st.markdown("Ask me anything about your audio analysis results!")
    
    # Display chat history
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Suggested questions
    if len(st.session_state.chat_messages) <= 1:  # Only show initially
        st.subheader("💡 Suggested Questions")
        suggestions = st.session_state.chat_system.get_suggested_questions()
        
        cols = st.columns(2)
        for i, suggestion in enumerate(suggestions):
            col = cols[i % 2]
            if col.button(suggestion, key=f"suggestion_{i}"):
                # Add user message and get response
                st.session_state.chat_messages.append({"role": "user", "content": suggestion})
                
                with st.spinner("Thinking..."):
                    response = st.session_state.chat_system.chat(suggestion)
                    st.session_state.chat_messages.append({"role": "assistant", "content": response})
                
                st.rerun()
    
    # Chat input
    if prompt := st.chat_input("Ask me about the audio analysis..."):
        # Add user message
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                response = st.session_state.chat_system.chat(prompt)
                st.markdown(response)
        
        # Add assistant message to history
        st.session_state.chat_messages.append({"role": "assistant", "content": response})

# Example usage function for testing
def test_chat_system():
    """Test the chat system with sample data"""
    
    # Sample analysis data
    sample_predictions = {
        "top_predictions": [
            {"class": "dog_bark", "percentage": 73.4, "confidence": 0.734},
            {"class": "gun_shot", "percentage": 14.2, "confidence": 0.142},
            {"class": "car_horn", "percentage": 8.1, "confidence": 0.081}
        ]
    }
    
    sample_risk = {
        "is_unsafe": False,
        "badge_text": "✅ Safe", 
        "detected_risks": [],
        "threshold_used": 0.6
    }
    
    sample_audio = {
        "filename": "test_dog_bark.wav",
        "duration": "4.0"
    }
    
    sample_model = {
        "macro_f1": 0.761
    }
    
    # Initialize chat
    chat = AudioAnalysisChat("test_api_key")
    chat.initialize_context(sample_predictions, sample_risk, sample_audio, sample_model)
    
    print("Welcome message:", chat.get_welcome_message())
    print("Suggested questions:", chat.get_suggested_questions())
    
    # Test conversation
    response = chat.chat("Why did the model predict dog bark?")
    print("AI Response:", response)

if __name__ == "__main__":
    test_chat_system()