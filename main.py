import langchain_helper as lch
import streamlit as st 

st.title("Pet Name Generator")

user_animal_type = st.sidebar.selectbox("What is your pet?", ("Cat", "Dog", "Hamster","Parrot", "Fish"))

# if user_animal_type == "Cat" or user_animal_type == "Dog" or user_animal_type == "Hamster" or user_animal_type == "Parrot" or user_animal_type == "fish":
pet_color = st.sidebar.text_area(label=f"What color is your {user_animal_type}?", max_chars=15)
    
if pet_color:
    response = lch.generate_pet_name(user_animal_type, pet_color)
    st.text(response)
    