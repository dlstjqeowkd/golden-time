"""사회초년생 특화 이상거래 조기경보 Streamlit 앱."""

import os
from datetime import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
ICON_PATH = BASE_DIR / "assets" / "golden_time_icon.png"
SCREEN_ICON_PATH = BASE_DIR / "assets" / "goldentime_icon.svg"
AGE_STATS_PATH = BASE_DIR / "data" / "police_voice_phishing_by_age_2025.csv"

st.set_page_config(page_title="Golden Time", page_icon=Image.open(ICON_PATH), layout="centered")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.pkl이 없습니다. 먼저 train_model.py를 실행해 주세요.")
    return joblib.load(MODEL_PATH)


def get_api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def classify_time(transaction_time: time) -> str:
    hour = transaction_time.hour
    if 6 <= hour < 18:
        return "주간(09-18)"
    if 18 <= hour < 24:
        return "야간(18-24)"
    return "심야(00-06)"


def get_age_statistics(age_group):
    source_group = "20대이하" if age_group in ["10대 미만", "10대", "20대"] else age_group.replace("70세 이상", "70대이상")
    police_data = pd.read_csv(AGE_STATS_PATH, encoding="cp949")
    ten_year_totals = police_data.iloc[:, 1:].sum()
    count = int(ten_year_totals[source_group])
    share = count / ten_year_totals.sum() * 100
    return source_group, count, share


def rule_based_explanation(risk_pct, amount_ratio, is_new, time_band, reason, age_group):
    factors = []
    if amount_ratio >= 3:
        factors.append(f"평소보다 거래금액이 {amount_ratio:.1f}배 큽니다")
    if is_new:
        factors.append("처음 거래하는 수취인입니다")
    if time_band == "심야(00-06)":
        factors.append("심야 시간대 거래입니다")
    if not factors:
        factors.append("금액·수취인·시간대에서 두드러진 위험 신호가 적습니다")

    source_group, count, share = get_age_statistics(age_group)
    age_explanation = f"경찰청 최근 10년(2016~2025년) 전화금융사기 피해 현황에서 {source_group}는 누적 {count:,}건({share:.1f}%)으로, 이 피해 건수 비중을 연령 가중치에 반영했습니다."

    if risk_pct >= 60:
        action = "이체를 잠시 보류하고 상대방을 다른 연락수단으로 확인하세요. 사기가 의심되면 금융회사 콜센터 또는 112에 문의하세요."
    elif risk_pct >= 30:
        action = "계좌번호와 수취인을 다시 확인하고, 재촉이나 대리송금 요청이 있었다면 거래를 보류하세요."
    else:
        action = "비교적 안전해 보이지만 최종 이체 전 수취인과 금액을 한 번 더 확인하세요."

    return f"위험도는 {risk_pct}%입니다. " + "; ".join(factors) + f". {age_explanation} 거래사유 ‘{reason}’도 위험도 계산에 반영했습니다. {action}"


def request_ai_explanation(details):
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY가 설정되지 않았습니다.")

    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    prompt = f"""다음 거래의 위험도를 사회초년생에게 쉬운 한국어로 설명하세요.
거래유형: {details['거래유형']}
화폐종류: {details['화폐종류']}
연령대: {details['연령대']}
경찰청 최근 10년(2016~2025년) 해당 연령구간 누적 피해 현황: {details['연령통계구간']} {details['연령피해건수']:,}건 ({details['연령피해비중']:.1f}%)
거래금액: {details['거래금액']:,}원 (평소의 {details['금액배수']}배)
신규 수취인: {'예' if details['신규수취인여부'] else '아니오'}
거래시간: {details['거래시각']} ({details['거래시간대']})
거래사유: {details['거래사유']}
모델 위험도: {details['risk_pct']}%
위험 요인을 2~3문장으로 설명하고, 필요한 행동 두 가지를 침착한 말투로 안내하세요."""
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


model = load_model()

normal_reasons = ["생활비/용돈", "월세/공과금 납부", "물품·서비스 구매 대금", "지인 간 정산", "저축/이체"]
caution_reasons = ["대출 상환/대출 관련 이체", "투자금 납입", "안전계좌로 이전 요청받음", "지인·연인의 긴급 자금 요청", "세관/택배 관련 비용", "알바/구인 관련 보증금·수수료"]
all_reasons = normal_reasons + caution_reasons + ["기타"]
usual_amount_options = {"10만원 미만": 50_000, "10~50만원": 300_000, "50~100만원": 750_000, "100만원 이상": 1_500_000}
account_age_options = {"1개월 미만": 1, "6개월 미만": 4, "1년 미만": 9, "1년 이상": 24}
age_options = ["10대 미만", "10대", "20대", "30대", "40대", "50대", "60대", "70세 이상"]

title_icon, title_text = st.columns([1, 7], vertical_alignment="center")
with title_icon:
    st.image(str(SCREEN_ICON_PATH), width=68)
with title_text:
    st.title("Golden Time")
st.markdown("#### 골든타임이란?")
st.write("사기 피해는 초기 대응이 골든타임입니다. 골든타임은 AI 기반으로 여러분의 거래 정보를 분석해, 이상거래 위험을 미리 알려드리고 대응 방법까지 안내하는 서비스입니다.")
st.write("")
st.caption("질문에 하나씩 답하면 거래 위험도를 확인할 수 있어요.")

st.markdown("""
<style>
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px;
    padding: 0.5rem;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.06);
}
.step-label { color: #667085; font-size: 0.9rem; margin-bottom: 0.25rem; }
.step-title { font-size: 1.35rem; font-weight: 700; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

if "wizard_step" not in st.session_state:
    st.session_state.wizard_step = 0
if "wizard_data" not in st.session_state:
    st.session_state.wizard_data = {
        "transaction_type": "국내송금",
        "currency": "KRW",
        "amount": 100_000,
        "usual_amount_label": next(iter(usual_amount_options)),
        "new_recipient_label": "아니오",
        "account_age_label": next(iter(account_age_options)),
        "age_group": "20대",
        "transaction_time": time(12, 0),
        "reason": all_reasons[0],
    }


def move_step(change):
    st.session_state.wizard_step = min(len(get_steps()), max(0, st.session_state.wizard_step + change))


def save_value(name):
    st.session_state.wizard_data[name] = st.session_state[f"input_{name}"]
    if name == "transaction_type" and st.session_state.wizard_data[name] == "해외송금":
        if st.session_state.wizard_data.get("currency") == "KRW":
            st.session_state.wizard_data["currency"] = "USD"


def save_amount():
    digits = "".join(character for character in st.session_state.input_amount if character.isdigit())
    amount = int(digits) if digits else 0
    st.session_state.wizard_data["amount"] = amount
    st.session_state.input_amount = f"{amount:,}"


def get_steps():
    steps = ["transaction_type"]
    if st.session_state.wizard_data["transaction_type"] == "해외송금":
        steps.append("currency")
    return steps + ["amount", "usual_amount_label", "new_recipient_label", "account_age_label", "age_group", "transaction_time", "reason"]


step = st.session_state.wizard_step
steps = get_steps()
total_steps = len(steps)
if step < total_steps:
    current_step = steps[step]
    st.progress((step + 1) / total_steps)
    st.markdown(f'<div class="step-label">{step + 1} / {total_steps} 단계</div>', unsafe_allow_html=True)

    with st.container(border=True):
        if current_step == "transaction_type":
            st.markdown('<div class="step-title">어떤 거래인가요?</div>', unsafe_allow_html=True)
            options = ["국내송금", "해외송금", "출금", "입금"]
            st.selectbox("거래유형", options, index=options.index(st.session_state.wizard_data["transaction_type"]), key="input_transaction_type", on_change=save_value, args=("transaction_type",))
        elif current_step == "currency":
            st.markdown('<div class="step-title">어떤 화폐로 송금하나요?</div>', unsafe_allow_html=True)
            currencies = ["USD", "JPY", "EUR", "CNY", "GBP", "기타"]
            selected = st.session_state.wizard_data["currency"]
            if selected not in currencies:
                selected = "USD"
            st.selectbox("화폐종류", currencies, index=currencies.index(selected), key="input_currency", on_change=save_value, args=("currency",))
        elif current_step == "amount":
            st.markdown('<div class="step-title">이번 거래금액은 얼마인가요?</div>', unsafe_allow_html=True)
            if "input_amount" not in st.session_state:
                st.session_state.input_amount = f'{st.session_state.wizard_data["amount"]:,}'
            st.text_input("거래금액", key="input_amount", on_change=save_amount, help="숫자를 입력하면 천 단위 쉼표가 자동 적용됩니다.")
            st.caption("원화 환산 금액을 입력해 주세요.")
        elif current_step == "usual_amount_label":
            st.markdown('<div class="step-title">평소에는 얼마 정도 거래하나요?</div>', unsafe_allow_html=True)
            options = list(usual_amount_options)
            st.selectbox("평소 거래금액대", options, index=options.index(st.session_state.wizard_data["usual_amount_label"]), key="input_usual_amount_label", on_change=save_value, args=("usual_amount_label",))
        elif current_step == "new_recipient_label":
            st.markdown('<div class="step-title">처음 거래하는 상대인가요?</div>', unsafe_allow_html=True)
            options = ["아니오", "예"]
            st.radio("신규 수취인 여부", options, index=options.index(st.session_state.wizard_data["new_recipient_label"]), horizontal=True, key="input_new_recipient_label", on_change=save_value, args=("new_recipient_label",))
        elif current_step == "account_age_label":
            st.markdown('<div class="step-title">계좌를 만든 지 얼마나 됐나요?</div>', unsafe_allow_html=True)
            options = list(account_age_options)
            st.selectbox("계좌 개설 기간", options, index=options.index(st.session_state.wizard_data["account_age_label"]), key="input_account_age_label", on_change=save_value, args=("account_age_label",))
        elif current_step == "age_group":
            st.markdown('<div class="step-title">연령대를 선택해 주세요.</div>', unsafe_allow_html=True)
            st.selectbox("연령대", age_options, index=age_options.index(st.session_state.wizard_data["age_group"]), key="input_age_group", on_change=save_value, args=("age_group",))
        elif current_step == "transaction_time":
            st.markdown('<div class="step-title">거래 예정 시간은 언제인가요?</div>', unsafe_allow_html=True)
            st.time_input("거래시간 (30분 단위)", value=st.session_state.wizard_data["transaction_time"], step=1800, key="input_transaction_time", on_change=save_value, args=("transaction_time",))
        elif current_step == "reason":
            st.markdown('<div class="step-title">거래사유를 선택해 주세요.</div>', unsafe_allow_html=True)
            st.selectbox("거래사유", all_reasons, index=all_reasons.index(st.session_state.wizard_data["reason"]), key="input_reason", on_change=save_value, args=("reason",))

        previous, next_button = st.columns([1, 2])
        with previous:
            if step > 0:
                st.button("이전", on_click=move_step, args=(-1,), use_container_width=True)
        with next_button:
            label = "위험도 계산하기" if step == total_steps - 1 else "다음 단계"
            st.button(label, type="primary", on_click=move_step, args=(1,), use_container_width=True)

if step == total_steps:
    data = st.session_state.wizard_data
    transaction_type = data["transaction_type"]
    currency = data["currency"] if transaction_type == "해외송금" else "KRW"
    amount = data["amount"]
    usual_amount = usual_amount_options[data["usual_amount_label"]]
    amount_ratio = round(amount / usual_amount, 2) if usual_amount else 0
    account_age = account_age_options[data["account_age_label"]]
    age_group = data["age_group"]
    is_new = 1 if data["new_recipient_label"] == "예" else 0
    transaction_time = data["transaction_time"]
    time_band = classify_time(transaction_time)
    reason = data["reason"]

    input_df = pd.DataFrame([{
        "거래유형": transaction_type,
        "화폐종류": currency,
        "거래금액": amount,
        "평소거래금액": usual_amount,
        "금액배수": amount_ratio,
        "계좌개설기간_개월": account_age,
        "연령대": age_group,
        "신규수취인여부": is_new,
        "거래시간대": time_band,
        "거래사유": reason,
    }])
    risk_pct = round(model.predict_proba(input_df)[0][1] * 100, 1)

    st.progress(1.0)
    st.markdown("### 분석 결과")
    if risk_pct >= 60:
        st.error(f"⚠️ 위험도 {risk_pct}% — 이상거래 가능성이 높습니다")
    elif risk_pct >= 30:
        st.warning(f"🟡 위험도 {risk_pct}% — 주의가 필요합니다")
    else:
        st.success(f"✅ 위험도 {risk_pct}% — 비교적 안전한 거래로 보입니다")

    age_stat_group, age_victim_count, age_victim_share = get_age_statistics(age_group)
    details = {
        "거래유형": transaction_type, "화폐종류": currency, "연령대": age_group, "거래금액": amount, "금액배수": amount_ratio,
        "신규수취인여부": is_new, "거래시각": transaction_time.strftime("%H:%M"),
        "거래시간대": time_band, "거래사유": reason, "risk_pct": risk_pct,
        "연령통계구간": age_stat_group, "연령피해건수": age_victim_count, "연령피해비중": age_victim_share,
    }
    with st.spinner("AI가 진단 중이에요..."):
        try:
            explanation = request_ai_explanation(details)
            title = "🤖 AI 진단"
        except Exception:
            explanation = rule_based_explanation(risk_pct, amount_ratio, is_new, time_band, reason, age_group)
            title = "🤖 AI 진단"
        st.markdown(f"### {title}")
        st.info(explanation)

    if st.button("입력 내용 수정하기", use_container_width=True):
        st.session_state.wizard_step = 0
        st.rerun()
