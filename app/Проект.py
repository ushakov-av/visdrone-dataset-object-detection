import streamlit as st

st.set_page_config(page_title="Home", layout="wide", page_icon="./images/home.png")

st.title("Проект по детекции")

# Content
st.markdown("""

Приложение позволяет детектировать 7 объектов на картинках:

  * 0: машина (car)
  * 1: фургон (van)
  * 2: грузовик (truck)
  * 3: трехколесный велосипед (tricycle)
  * 4: тент-трехколесный велосипед (awning-tricycle)
  * 5: автобус (bus)
  * 6: мотор (motor)
""")
