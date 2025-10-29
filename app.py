import streamlit as st
import re
import json
import time
from google import genai
from google.genai.errors import APIError as GeminiAPIError
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from typing import List, Dict, Any, Optional

# --- КОНФИГУРАЦИЯ GEMINI И API КЛЮЧИ ---
# Глобальные переменные объявляются здесь:
WORKING_MODEL_NAME = None 
API_KEYS_LOADED = False
DEMO_MODE = False

try:
    # Ключи берутся из .streamlit/secrets.toml
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    PSE_ID = st.secrets["PSE_ID"]
    
    # Инициализация Gemini Client
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    API_KEYS_LOADED = True
except KeyError:
    DEMO_MODE = True
except Exception:
    DEMO_MODE = True


# --- ДИНАМИЧЕСКИЙ ВЫБОР РАБОЧЕЙ МОДЕЛИ ---
@st.cache_resource
def get_working_model_name() -> Optional[str]:
    """
    Запрашивает у API список доступных моделей и выбирает лучшую.
    """
    global DEMO_MODE 
    
    if DEMO_MODE: 
        return None

    PRIORITIZED_MODELS = [
        'gemini-2.5-flash',
        'gemini-pro',
        'gemini-1.5-flash'
    ]

    try:
        # ❗️ ИСПРАВЛЕНИЕ: Фильтруем по имени, так как атрибут supported_generation_methods удален.
        # Берем только те, что начинаются с 'models/gemini-'
        all_available_models = [m.name for m in client.models.list() if m.name.startswith('models/gemini-')]
        
        # Убираем префикс 'models/' для сравнения
        available_short_names = [name.split('/')[-1] for name in all_available_models]
        
        for priority_name in PRIORITIZED_MODELS:
            # Ищем, есть ли приоритетное имя в списке доступных
            if priority_name in available_short_names:
                # Возвращаем полное имя, как его требует API
                full_name = f"models/{priority_name}"
                return full_name 
        
        # Если ни одна из приоритетных моделей не найдена
        if all_available_models:
            first_available = all_available_models[0]
            st.warning(f"⚠️ ПРИМЕНЕНА ЗАПАСНАЯ МОДЕЛЬ: Используем первую доступную: {first_available}")
            return first_available
        else:
            st.error("❌ КРИТИЧЕСКАЯ ОШИБКА: Ваш ключ не имеет доступа ни к одной модели. Переход в ДЕМО-РЕЖИМ.")
            DEMO_MODE = True
            return None

    except Exception as e:
        st.error(f"❌ ОШИБКА ПОЛУЧЕНИЯ СПИСКА МОДЕЛЕЙ (Проверьте Биллинг): {e}")
        DEMO_MODE = True
        return None

if not DEMO_MODE:
    WORKING_MODEL_NAME = get_working_model_name()
    if not WORKING_MODEL_NAME:
        DEMO_MODE = True
        
# --- СИСТЕМНЫЙ ПРОМПТ (Инструкция для Gemini) ---
SYSTEM_PROMPT = """
Ты являешься экспертом по лингвистическому анализу казахского текста.

Твоя задача:
1.  **Проанализировать** предоставленный казахский текст (новость).
2.  **Извлечь** 5-7 наиболее значимых ключевых слов (лемм, в начальной форме).
3.  **Определить** доминирующий тип аргументативной связи из списка НИЖЕ.
4.  **Определить Тональность** (ПОЗИТИВНАЯ, НЕГАТИВНАЯ, НЕЙТРАЛЬНАЯ) и **Объективность** (ОБЪЕКТИВНЫЙ (на фактах), СУБЪЕКТИВНЫЙ (на мнениях)).
5.  **Извлечь Ключевой тезис/Цитату**: Найти одно самое сильное предложение, которое лучше всего отражает основной аргумент новости.
6.  **Вернуть результат строго в формате JSON**, используя предоставленную схему.

**СПИСОК ТИПОВ СВЯЗЕЙ ДЛЯ КЛАССИКАЦИИ:**
[
"1. Себеп-салдарлық байланыс (Причинно-следственная)",
"2. Мақсаттық байланыс (Целевая)",
"3. Шарттық байланыс (Условная)",
"4. Уступиялық байланыс (Уступительная)",
"5. Қарама-қарсылық байланысы (Противопоставительная)",
"6. Салыстырмалы байланыс (Сравнительная)",
"7. Қорытынды / тұжырымдық байланыс (Выводная)",
"8. Қосымша (толықтыру) байланысы (Добавочная / уточняющая)",
"9. Түсіндірмелі байланыс (Пояснительная)",
"10. Мезгілдік байланыс (Временная / последовательная)",
"11. Модальдық / бағалауыш байланыс (Оценочная / модальная)",
"12. Мақұлдау / растама байланысы (Подтверждающая)",
"13. Мысал келтіру байланысы (Иллюстративная / пример)",
"14. Альтернативті байланыс (Альтернативная)",
"15. Интертекстуалдық / сілтеме байланысы (Ссылка на источник)",
"16. Құрылымдық / өтпелі байланыс (Структурная / переходная)",
"17. Инференциалдық (логикалық) байланыс (Логическая, умозаключительная)"
]
"""

# --- СХЕМА JSON ДЛЯ GEMINI ---
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "keywords": {
            "type": "ARRAY",
            "description": "5-7 ключевых слов из текста в начальной форме.",
            "items": {"type": "STRING"}
        },
        "relation_type": {
            "type": "STRING",
            "description": "Определенный тип аргументативной связи из предоставленного списка."
        },
        "sentiment": {
            "type": "STRING",
            "description": "Тональность текста (ПОЗИТИВНАЯ, НЕГАТИВНАЯ, НЕЙТРАЛЬНАЯ)."
        },
        "objectivity": {
            "type": "STRING",
            "description": "Оценка объективности (ОБЪЕКТИВНЫЙ или СУБЪЕКТИВНЫЙ)."
        },
        "key_thesis": {
            "type": "STRING",
            "description": "Самое сильное предложение или ключевой тезис из текста, выражающий основной аргумент."
        }
    },
    "required": ["keywords", "relation_type", "sentiment", "objectivity", "key_thesis"]
}

# ===============================================================
# ФУНКЦИИ API И FALLBACK
# ===============================================================

def create_demo_analysis(text: str) -> Dict[str, Any]:
    """Возвращает имитированные результаты анализа для ДЕМО-РЕЖИМА."""
    if "кризис" in text.lower() or "баға" in text.lower():
        sentiment = "НЕГАТИВНАЯ"
        relation = "5. Қарама-қарсылық байланысы"
    else:
        sentiment = "НЕЙТРАЛЬНАЯ"
        relation = "1. Себеп-салдарлық байланыс"

    return {
        "keywords": ["демонстрация", "анализ", "қорытынды", "сараптама", "Gemini", "тест"],
        "relation_type": relation,
        "sentiment": sentiment,
        "objectivity": "ОБЪЕКТИВНЫЙ (Имитация)",
        "key_thesis": "Это демонстрационный результат. Для реального анализа введите API-ключи.",
    }

@st.cache_data(show_spinner=True) 
def analyze_with_gemini(news_text: str) -> Optional[Dict[str, Any]]:
    """
    Выполняет извлечение ключевых слов и классификацию через Gemini API 
    или возвращает заглушку в ДЕМО-РЕЖИМЕ.
    """
    if DEMO_MODE:
        return create_demo_analysis(news_text)
    
    retries = 3
    delay_seconds = 2

    for i in range(retries):
        try:
            response = client.models.generate_content(
                model=WORKING_MODEL_NAME, 
                contents=[{"role": "user", "parts": [{"text": f"Проанализируй этот казахский текст: {news_text}"}]}],
                config={"system_instruction": SYSTEM_PROMPT, "response_mime_type": "application/json", "response_schema": RESPONSE_SCHEMA}
            )
            return json.loads(response.text)
        
        except GeminiAPIError as e:
            error_msg = str(e)
            if "503" in error_msg or "UNAVAILABLE" in error_msg:
                st.warning(f"⏳ Модель перегружена (503). Попытка {i+1} из {retries}. Повтор через {delay_seconds} сек...")
                time.sleep(delay_seconds)
                continue
            else:
                st.error(f"Ошибка Gemini API: {error_msg}. Проверьте ключи и доступ.")
                return None
        except Exception as e:
            st.error(f"Ошибка Gemini Client (или JSON): {e}.")
            return None
    
    st.error("Ошибка Gemini API: Модель остается перегруженной после нескольких попыток. Пожалуйста, попробуйте позже.")
    return None

@st.cache_data(show_spinner=True)
def real_google_search(api_key: str, cse_id: str, query: str) -> List[Dict[str, str]]:
    """
    Выполняет реальный поиск через Google Custom Search API 
    или возвращает заглушку в ДЕМО-РЕЖИМЕ.
    """
    if DEMO_MODE:
        return [
            {"title": "Демо: Новости Казахстана о климате", "snippet": "Бұл демонстрациялық нәтиже, себебі API-ключтары енгізілмеген. Нақты іздеу үшін ключьтерді енгізіңіз.", "link": "#", "displayLink": "demo.google.kz"},
            {"title": "Демо: Инфляция и экономика (имитация)", "snippet": "Экономикадағы күрделі мәселелерге байланысты бағалар өсуде, алайда Үкімет қолдау шараларын қабылдауға тырысуда.", "link": "#", "displayLink": "demo.kz"},
            {"title": "Demo: New law on investment (English)", "snippet": "The new law on investment will stimulate economic growth, therefore many experts expect stabilization in the second half of the year.", "link": "#", "displayLink": "demo.en"}
        ]

    try:
        service = build("customsearch", "v1", developerKey=api_key)
        res = service.cse().list(q=query, cx=cse_id, num=5).execute()
        return res.get('items', [])
    except HttpError as e:
        st.error(f"Ошибка Google Search API ({e.resp.status}): Проверьте GOOGLE_API_KEY и PSE_ID.")
        return []
    except Exception as e:
        st.error(f"Непредвиденная ошибка поиска: {e}")
        return []

# ===============================================================
# Вспомогательные функции
# ===============================================================

def generate_search_query(keywords: List[str]) -> str:
    if not keywords:
        return ""
    return "жаңалықтар " + " ".join(keywords)

def highlight_text(text: str, keywords: List[str]) -> str:
    if not keywords:
        return text
    pattern = r'\b(' + '|'.join(re.escape(k) for k in keywords) + r')\b'
    highlighted = re.sub(pattern, r'<mark style="background-color: #ffc107;">\1</mark>', text, flags=re.IGNORECASE)
    return highlighted

def get_sentiment_icon(sentiment: str) -> str:
    if 'ПОЗИТИВНАЯ' in sentiment:
        return "😊", "green"
    elif 'НЕГАТИВНАЯ' in sentiment:
        return "😠", "red"
    return "😐", "gray"

def get_objectivity_icon(obj: str) -> str:
    if 'ОБЪЕКТИВНЫЙ' in obj:
        return "✅", "blue"
    elif 'СУБЪЕКТИВНЫЙ' in obj:
        return "💬", "orange"
    return "❓", "gray"


def display_analysis_results(gemini_result: Dict[str, Any]):
    """Вспомогательная функция для отображения результатов анализа Gemini (РАСШИРЕННАЯ)."""
    
    col1, col2, col3 = st.columns([1, 1, 3])
    
    sentiment, sentiment_color = get_sentiment_icon(gemini_result.get('sentiment', ''))
    obj_icon, obj_color = get_objectivity_icon(gemini_result.get('objectivity', ''))
    
    with col1:
        st.markdown(f"**Тональность:** <span style='color:{sentiment_color};'>{sentiment} {gemini_result.get('sentiment', 'Н/Д')}</span>", unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"**Объективность:** <span style='color:{obj_color};'>{obj_icon} {gemini_result.get('objectivity', 'Н/Д')}</span>", unsafe_allow_html=True)

    with col3:
        st.markdown(f"**🎯 Тип связи:** <span style='color:#007bff; font-size: 1.1em;'>**{gemini_result.get('relation_type', 'Не определен')}**</span>", unsafe_allow_html=True)
        
    st.markdown(f"**🔑 Ключевые слова:** `{', '.join(gemini_result.get('keywords', []))}`")
    
    with st.expander("Ключевой тезис/Цитата"):
        st.markdown(f"> *{gemini_result.get('key_thesis', 'Не удалось извлечь.')}*")
    
# ===============================================================
# ИНТЕРФЕЙС STREAMLIT
# ===============================================================

st.set_page_config(page_title="Kazakh NLP Analyzer", layout="wide")
st.title("🇰🇿 Анализатор аргументации (Полная аналитика)")

if DEMO_MODE:
    st.warning("🚨 РЕЖИМ ДЕМОНСТРАЦИИ: Вы работаете без API-ключей. Результаты анализа и поиска являются **имитацией**. Для реального анализа настройте `.streamlit/secrets.toml`.")
elif not WORKING_MODEL_NAME:
    st.error("❌ КРИТИЧЕСКАЯ ОШИБКА: Ваши ключи загружены, но не найдена рабочая модель Gemini. Проверьте Биллинг и активацию 'Generative Language API'.")
    st.stop()


# --- Создаем две вкладки ---
tab1, tab2 = st.tabs(["▶️ Анализ по тексту", "🔍 Поиск по теме"])

# ===============================================================
# ВКЛАДКА 1: АНАЛИЗ ПО ТЕКСТУ (Исходная новость)
# ===============================================================
with tab1:
    st.header("1. Введите текст новости (на казахском):")
    example_news = "Зерттеу қорытындысы бойынша, климаттың өзгеруіне адам факторы себеп болады, сондықтан барлық елдер шығарындыларды қысқартуы қажет. Бірақ кейбір сарапшылар бұл пікірмен келіспейді, алайда көпшілігі осы бағытты ұстанады."
    news_text = st.text_area("Текст новости для анализа:", value=example_news, height=150, key="text_analyzer_input")

    if st.button("Анализ (Gemini) и Поиск (Google)", key="analyze_and_search_btn"):
        if not news_text.strip():
            st.warning("Пожалуйста, введите текст для анализа.")
            st.stop()
            
        # 1. Анализ Gemini
        with st.spinner(f"⏳ Анализирую текст (Модель: {WORKING_MODEL_NAME or 'ДЕМО'})..."):
            gemini_result = analyze_with_gemini(news_text)

        if gemini_result:
            st.header("2. Результаты лингвистического анализа (Gemini):")
            display_analysis_results(gemini_result)
            
            # 2. Поиск Google
            st.header("3. Похожие новости (РЕАЛЬНЫЕ результаты Google):")
            keywords = gemini_result.get('keywords', [])
            search_query = generate_search_query(keywords)
            st.info(f"Сгенерированный запрос для Google: **{search_query}**")
            
            with st.spinner("🌐 Выполняю поиск..."):
                results = real_google_search(GOOGLE_API_KEY, PSE_ID, search_query)
            
            if not results:
                st.success("По вашему запросу ничего не найдено.")
            else:
                for i, item in enumerate(results):
                    st.subheader(f"Результат {i+1}: {item.get('title', 'Без заголовка')}")
                    snippet = item.get('snippet', '...').replace('\n', ' ')
                    highlighted_snippet = highlight_text(snippet, keywords)
                    st.markdown(f"> {highlighted_snippet}", unsafe_allow_html=True)
                    st.caption(f"Источник: [{item.get('displayLink', '')}]({item.get('link', '')})")

# ===============================================================
# ВКЛАДКА 2: ПОИСК ПО ТЕМЕ (Инструмент исследования)
# ===============================================================
with tab2:
    st.header("1. Введите тему для поиска новостей (на казахском или русском):")
    search_topic = st.text_input("Тема:", value="инфляция в Казахстане", key="topic_search_input")

    if st.button("Поиск (Google)", key="search_topic_btn"):
        if not search_topic.strip():
            st.warning("Пожалуйста, введите тему для поиска.")
            st.stop()
            
        with st.spinner("🌐 Выполняю поиск..."):
            results = real_google_search(GOOGLE_API_KEY, PSE_ID, search_topic)
            st.session_state.search_results_topic = results

    # Отображаем результаты, если они есть в сессии
    if 'search_results_topic' in st.session_state:
        st.header("2. Результаты поиска:")
        
        results = st.session_state.search_results_topic
        if not results:
            st.success("По вашему запросу ничего не найдено.")
        else:
            for i, item in enumerate(results):
                st.subheader(f"Результат {i+1}: {item.get('title', 'Без заголовка')}")
                snippet = item.get('snippet', '...').replace('\n', ' ')
                st.markdown(f"> {snippet}")
                st.caption(f"Источник: [{item.get('displayLink', '')}]({item.get('link', '')})")

                # Кнопка для запуска анализа КОНКРЕТНО ЭТОГО результата
                if st.button(f"Полный анализ этого результата (№{i+1})", key=f"analyze_res_{i}"):
                    
                    with st.spinner(f"⏳ Анализирую результат №{i+1} (Модель: {WORKING_MODEL_NAME or 'ДЕМО'})..."):
                        full_text = snippet 
                        if 'pagemap' in item and 'metatags' in item['pagemap'] and item['pagemap']['metatags']:
                            full_text = item['pagemap']['metatags'][0].get('og:description', snippet)
                        
                        gemini_result = analyze_with_gemini(full_text)
                    
                    if gemini_result:
                        # Показываем анализ прямо под этим результатом
                        with st.container(border=True):
                            st.markdown("##### 🔬 Экспресс-анализ (Gemini):")
                            display_analysis_results(gemini_result)
                    else:
                        st.error("Не удалось проанализировать этот фрагмент.")
                
                st.divider()