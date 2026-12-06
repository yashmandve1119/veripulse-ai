import time
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Page Setup (Mobile & Desktop Friendly)
st.set_page_config(
    page_title="VeriPulse AI",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 2. Mobile App (PWA) Meta Tags + Animated Glassmorphism CSS
st.markdown("""
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="mobile-web-app-capable" content="yes">
<meta name="theme-color" content="#070b14">

<style>
@import url('https://googleapis.com');

* {
    font-family: 'Plus Jakarta Sans', sans-serif;
    box-sizing: border-box;
}

/* Hide Streamlit Default Top Header & Footer for Native App Feel */
header[data-testid="stHeader"] {
    background: transparent !important;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Dark Futuristic Background */
.stApp {
    background: radial-gradient(circle at 15% 20%, rgba(99, 102, 241, 0.25), transparent 40%),
                radial-gradient(circle at 85% 30%, rgba(236, 72, 153, 0.22), transparent 40%),
                radial-gradient(circle at 50% 85%, rgba(16, 185, 129, 0.18), transparent 45%),
                #070b14;
    color: #f8fafc;
    overflow-x: hidden;
}

/* Floating Animated Background Orbs */
.orb {
    position: fixed;
    border-radius: 50%;
    filter: blur(65px);
    z-index: 0;
    pointer-events: none;
    animation: floatOrb 8s ease-in-out infinite alternate;
}

.orb-1 {
    width: 220px;
    height: 220px;
    background: rgba(139, 92, 246, 0.35);
    top: 5%;
    left: -10%;
}

.orb-2 {
    width: 250px;
    height: 250px;
    background: rgba(6, 182, 212, 0.28);
    bottom: 8%;
    right: -10%;
    animation-delay: 2s;
}

@keyframes floatOrb {
    0% { transform: translate(0px, 0px) scale(1); }
    50% { transform: translate(20px, -25px) scale(1.08); }
    100% { transform: translate(-15px, 15px) scale(0.95); }
}

/* Mobile-Optimized Hero Card */
.hero-box {
    position: relative;
    z-index: 1;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 22px;
    padding: 22px 20px;
    margin-bottom: 18px;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
    animation: slideDownFade 0.75s cubic-bezier(0.16, 1, 0.3, 1);
}

.badge-pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    background: linear-gradient(90deg, rgba(99,102,241,0.3), rgba(236,72,153,0.3));
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #c4b5fd;
    margin-bottom: 10px;
    animation: pulseGlow 2.2s infinite;
}

.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    line-height: 1.2;
    margin: 0 0 8px 0;
    background: linear-gradient(90deg, #ffffff 10%, #a5b4fc 45%, #f472b6 85%, #34d399 100%);
    background-size: 220% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientShift 4.5s linear infinite;
}

.hero-sub {
    color: #cbd5e1;
    font-size: 0.92rem;
    margin: 0;
    line-height: 1.45;
}

/* Textarea Styling */
.stTextArea textarea {
    background: rgba(15, 23, 42, 0.85) !important;
    color: #f8fafc !important;
    border: 1.5px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 16px !important;
    padding: 14px !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
}

.stTextArea textarea:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 4px rgba(129, 140, 248, 0.22), 0 0 22px rgba(129, 140, 248, 0.25) !important;
}

/* Animated Touch-Friendly Button */
.stButton > button {
    width: 100%;
    border: none !important;
    border-radius: 15px !important;
    padding: 15px 22px !important;
    font-size: 1.02rem !important;
    font-weight: 700 !important;
    color: white !important;
    background: linear-gradient(135deg, #6366f1, #ec4899, #8b5cf6) !important;
    background-size: 200% 200% !important;
    box-shadow: 0 10px 25px rgba(99, 102, 241, 0.42) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    animation: gradientShift 3.5s ease infinite !important;
}

.stButton > button:active {
    transform: scale(0.97) !important;
}

/* Result Cards */
.result-card {
    border-radius: 20px;
    padding: 20px;
    margin-top: 16px;
    backdrop-filter: blur(14px);
    animation: popUpCard 0.5s cubic-bezier(0.22, 1, 0.36, 1);
}

.card-fake {
    background: rgba(127, 29, 29, 0.42);
    border: 1px solid rgba(248, 113, 113, 0.5);
    box-shadow: 0 15px 35px rgba(239, 68, 68, 0.25);
}

.card-spam {
    background: rgba(120, 53, 15, 0.42);
    border: 1px solid rgba(251, 191, 36, 0.5);
    box-shadow: 0 15px 35px rgba(245, 158, 11, 0.22);
}

.card-real {
    background: rgba(6, 78, 59, 0.42);
    border: 1px solid rgba(52, 211, 153, 0.5);
    box-shadow: 0 15px 35px rgba(16, 185, 129, 0.25);
}

.result-title {
    font-size: 1.3rem;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.result-desc {
    color: #e2e8f0;
    font-size: 0.92rem;
    margin-bottom: 14px;
    line-height: 1.45;
}

/* Animated Progress Bar */
.meter-track {
    width: 100%;
    height: 12px;
    background: rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 6px;
}

.meter-fill {
    height: 100%;
    border-radius: 999px;
    animation: fillBar 1s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}

/* Keyframes */
@keyframes slideDownFade {
    from { opacity: 0; transform: translateY(-18px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes popUpCard {
    0% { opacity: 0; transform: translateY(20px) scale(0.95); }
    100% { opacity: 1; transform: translateY(0) scale(1); }
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(168, 85, 247, 0.4); }
    50% { box-shadow: 0 0 16px 4px rgba(168, 85, 247, 0.25); }
}

@keyframes fillBar {
    from { width: 0%; }
}
</style>

<div class="orb orb-1"></div>
<div class="orb orb-2"></div>
""", unsafe_allow_html=True)

# 3. Training Dataset (English + Hinglish Viral Messages)
data = {
    "text": [
        "Breaking: Government announces free Rs 10,000 for every citizen who forwards this WhatsApp message to 10 groups.",
        "Scientists confirm drinking hot lemon water cures all types of cancer in 24 hours without medicine.",
        "RBI is banning all Rs 500 notes starting tomorrow midnight. Withdraw all your cash immediately.",
        "NASA warns that Earth will go completely dark for 6 days next week due to a solar storm.",
        "UNESCO has declared the Indian National Anthem as the best anthem in the world.",
        "5G mobile towers are spreading viruses and causing birds to fall from the sky.",
        "Click this link to claim your free laptop under the Prime Minister Youth Scheme before tonight.",
        "Secret miracle herb found in Himalayas that makes you lose 15 kg weight in 3 days.",
        "Sarkar sabhi students ko free smartphone de rahi hai, turant niche diye link par form bharein aur 10 logo ko share karein.",
        "CONGRATULATIONS! You have won a brand new iPhone 16 Pro. Click here to pay shipping fee and claim.",
        "URGENT: Your bank account will be suspended today. Update your KYC details on this link now.",
        "Earn Rs 5,000 to Rs 10,000 daily working from home on your mobile. Message on WhatsApp now.",
        "You have received a lottery prize of $500,000. Send your bank details and OTP to transfer funds.",
        "Aapka SBI account block hone wala hai, turant apna PAN card aur OTP update karein is link par.",
        "ISRO successfully launched its latest earth observation satellite from Sriharikota today.",
        "The Reserve Bank of India kept the repo rate unchanged at 6.5 percent in its monetary policy meeting.",
        "Indian cricket team won the test series after a strong performance by the bowling unit.",
        "Heavy rainfall is expected in coastal Maharashtra over the next 48 hours, says weather department.",
        "The Ministry of Education released the new academic calendar for central universities.",
        "Hey, please send me the notes from today's Artificial Intelligence lecture when you get free.",
        "Your train ticket PNR 4512983412 has been confirmed for tomorrow morning.",
        "Kal subah 10 baje college lab mein AI practical ka viva hai, file leke aana."
    ],
    "label": [
        "Fake News", "Fake News", "Fake News", "Fake News", "Fake News", "Fake News", "Fake News", "Fake News", "Fake News",
        "Spam / Scam", "Spam / Scam", "Spam / Scam", "Spam / Scam", "Spam / Scam",
        "Real / Safe", "Real / Safe", "Real / Safe", "Real / Safe", "Real / Safe", "Real / Safe", "Real / Safe", "Real / Safe"
    ]
}

df = pd.DataFrame(data)
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X = vectorizer.fit_transform(df["text"])
model = MultinomialNB()
model.fit(X, df["label"])

# 4. Hero Header
st.markdown("""
<div class="hero-box">
    <div class="badge-pill">⚡ Mobile AI Neural Shield</div>
    <h1 class="hero-title">VeriPulse AI Scanner</h1>
    <p class="hero-sub">WhatsApp forward, viral news, ya suspicious SMS paste karein — AI turant scan karke asliyat batayega.</p>
</div>
""", unsafe_allow_html=True)

# 5. Quick One-Tap Demo Buttons (Mobile Friendly)
