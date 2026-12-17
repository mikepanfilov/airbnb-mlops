import pandas as pd
import streamlit as st

st.set_page_config(page_title="Анализ предсказаний [Airbnb]", layout="wide")
st.title("Анализ предсказаний [Airbnb]")
st.caption("Прогнозы")
st.caption("базовая выборка - июнь")
st.caption("новая выборка - сентябрь")

base_file = st.sidebar.file_uploader("Базовая выборка [CSV]", type=["csv"])
new_file = st.sidebar.file_uploader("Новая выборка [CSV]", type=["csv"])

base = pd.read_csv(base_file if base_file is not None else "predictions/base.csv")
new = pd.read_csv(new_file if new_file is not None else "predictions/new.csv")

# подстраховка
if "prediction" not in base.columns or "prediction" not in new.columns:
    st.error("Не хватает столбца prediction")
    st.stop()

st.subheader("Показатели")
c1, c2, c3 = st.columns(3)
c1.metric("Объектов в новой выборке", len(new), len(new) - len(base))
c2.metric("Средний прогноз", f"{new['prediction'].mean():.1f}",
          f"{new['prediction'].mean() - base['prediction'].mean():+.1f}")
c3.metric("Медианный прогноз", f"{new['prediction'].median():.1f}",
          f"{new['prediction'].median() - base['prediction'].median():+.1f}")

st.subheader("Статистики прогнозов")
st.dataframe(pd.DataFrame({"Базовая": base["prediction"].describe(),
                           "Новая": new["prediction"].describe()}).round(1))

st.subheader("Распределение прогнозов (доля объектов)")
bins = [0, 50, 100, 150, 200, 300, 500, 1000, float("inf")]
hist = pd.DataFrame({
    "Базовая": pd.cut(base["prediction"], bins).value_counts(normalize=True, sort=False),
    "Новая": pd.cut(new["prediction"], bins).value_counts(normalize=True, sort=False),
})
hist.index = hist.index.astype(str)
st.bar_chart(hist, stack=False, sort=False) # чтобы порядок как в таблице

if "room_type" in base.columns and "room_type" in new.columns:
    st.subheader("Прогноз по типу жилья")
    by_room = pd.DataFrame({"Базовая": base.groupby("room_type")["prediction"].mean(),
                            "Новая": new.groupby("room_type")["prediction"].mean()})
    st.bar_chart(by_room, stack=False)

st.subheader("Новая выборка [top50]")
st.dataframe(new.head(50))
