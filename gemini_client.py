"""
Google Gemini AI client for generating general medical guidance.
"""

import logging
import os
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

class GeminiClient:
    def __init__(self):
        """Initialize Gemini client with API key"""
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        
        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-2.5-flash"

    async def get_medical_advice(self, symptoms: str, language: str) -> str:
        """
        Generate general health guidance based on user symptoms and language preference.
        
        Args:
            symptoms (str): User-described symptoms
            language (str): Language in which the advice should be returned
        
        Returns:
            str: Medical advice or fallback guidance
        """
        try:
            prompt = self._create_medical_prompt(symptoms, language)
            logger.info(f"Requesting medical advice for symptoms in {language}...")

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=500,
                    top_p=0.8
                )
            )

            if hasattr(response, "text") and response.text.strip():
                advice = response.text.strip()
                logger.info("Medical advice generated successfully.")
                return advice
            else:
                logger.warning("Received empty response from Gemini. Using fallback advice.")
                return self._get_fallback_advice(language)
        
        except Exception as e:
            logger.error(f"Exception while fetching medical advice: {e}")
            return self._get_fallback_advice(language)

    def _create_medical_prompt(self, symptoms: str, language: str) -> str:
        """
        Create a language-aware prompt for generating responsible medical guidance.
        """
        language_intros = {
            "English": "Please respond in English.",
            "Hindi": "कृपया नीचे दिए गए लक्षणों के लिए हिंदी में उत्तर दें।",
            "Marathi": "कृपया खालील लक्षणांसाठी मराठीत उत्तर द्या."
        }
        intro = language_intros.get(language, "Please respond in English.")

        return f"""
{intro}

You are a professional virtual medical assistant offering safe, general health guidance.

GUIDELINES:
- Provide general over-the-counter medication suggestions (if applicable).
- Share relevant precautions, lifestyle tips, and supportive advice.
- Do NOT diagnose or offer treatment for complex or emergency conditions.
- Strongly recommend consulting a qualified doctor for proper medical evaluation.
- Keep the response brief yet informative (under 300 words).
- Respond in the {language} language.

SYMPTOMS: {symptoms}

Please provide helpful and responsible advice for the symptoms mentioned above.
Include guidance on when to seek professional medical care.
This is for informational purposes only and not a substitute for professional diagnosis.
Respond in {language}.
"""

    def _get_fallback_advice(self, language: str) -> str:
        """
        Provide fallback health guidance if Gemini fails or returns no content.
        """
        fallback_messages = {
            "English": (
                "Thank you for reaching out. I'm currently unable to provide detailed advice for these symptoms.\n\n"
                "**General Health Tips:**\n"
                "• Stay well-hydrated and take adequate rest\n"
                "• Monitor your symptoms regularly\n"
                "• Avoid self-medication unless guided by a healthcare provider\n"
                "• Consult a certified doctor if symptoms persist, worsen, or are severe\n\n"
                "_This is not medical advice. Always consult a licensed medical professional._"
            ),
            "Hindi": (
                "आपके संपर्क करने के लिए धन्यवाद। मैं इस समय आपके लक्षणों के लिए विस्तृत सलाह देने में असमर्थ हूं।\n\n"
                "**सामान्य स्वास्थ्य सुझाव:**\n"
                "• पर्याप्त पानी पिएं और आराम करें\n"
                "• लक्षणों की निगरानी करते रहें\n"
                "• बिना डॉक्टर की सलाह के दवाएं न लें\n"
                "• यदि लक्षण बने रहें या गंभीर हों तो तुरंत डॉक्टर से संपर्क करें\n\n"
                "_यह केवल सामान्य जानकारी है, कृपया उचित इलाज के लिए डॉक्टर से संपर्क करें।_"
            ),
            "Marathi": (
                "तुमच्या संपर्काबद्दल धन्यवाद. मी सध्या तुमच्या लक्षणांसाठी सविस्तर सल्ला देऊ शकत नाही.\n\n"
                "**सामान्य आरोग्य सूचना:**\n"
                "• भरपूर पाणी प्या आणि पुरेसा आराम घ्या\n"
                "• लक्षणांचे निरीक्षण करत राहा\n"
                "• डॉक्टरांच्या सल्ल्याशिवाय औषधे घेणे टाळा\n"
                "• लक्षणे गंभीर असल्यास त्वरित डॉक्टरांचा सल्ला घ्या\n\n"
                "_ही माहिती केवळ मार्गदर्शनासाठी आहे. कृपया डॉक्टरांचा सल्ला घ्या._"
            )
        }
        return fallback_messages.get(language, fallback_messages["English"])
