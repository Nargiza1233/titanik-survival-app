import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

#SAHIFA SOZLAMALARI
st.set_page_config (
    page_title= 'Survival Status 🚣',
    layout= 'wide'
)
img = Image.open('roserasm.jpg')
col1, col2, col3 = st.columns([1,2,1])
with col2: 
    st.image(img, use_container_width=True)

st.markdown ( "<h1 style = 'text-align: center; color:#1E88E5; '> TITANIC</h1> ", 
            unsafe_allow_html= True
              )
#DATa

df =pd.read_csv ("titanic.csv")
@st.cache_data
def load_data():
   return pd.read_csv("titanic.csv")

@st.cache_resource
def train_model(X,y):
    model = RandomForestClassifier(n_estimators=100, random_state= 42)
    model.fit(X,y)
    return model



X =df.drop(columns = ['PassengerId', 'Ticket', 'Cabin', 'Name','Survived'])
y = df['Survived']
X['Age'] = X['Age'].fillna(X['Age'].mean())
X['Embarked'] = X['Embarked'].fillna(X['Embarked'].mode()[0])

# X = df.drop(columns=['PassengerId', 'Ticket', 'Cabin', 'Name',  'Survived'])


X['Sex'] = X['Sex'].map({
    "male":1,
    "female":0
})
X['Embarked'] = X['Embarked'].map({
    "S":1,
    "C":2,
    'Q':3})

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3, random_state=42)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

#STREAMLIT IU

st.title("Titanic Survival Prediction Dashboard")
st.write("Machine Learning Project")
#DATASETNI KO'RSATISH
st.subheader('Passanger details')
st.dataframe(df.drop(columns=['Name','Cabin','Ticket','PassengerId']).head())

#GRAFIKLAR
fig = px.histogram(
    df,
    x = 'Sex',
    color= 'Survived',
    barmode= 'group',
    title = 'Survival by gender'
)
st.plotly_chart(fig)


st.sidebar.header("Passenger Information")
pclass = st.sidebar.selectbox("Pclass",[1,2,3])
age = st.sidebar.number_input("Age",min_value=0,max_value=80,value=30,step=1)
sex = st.sidebar.selectbox("Sex",['male','female'])
sibsp = st.sidebar.number_input("SibSp",min_value=0, max_value=8, value=0, step=1)
parch = st.sidebar.number_input("Parch", min_value=0, max_value=6, value=0, step=1)
fare = st.sidebar.slider("Fare",0,500,50)
embarked = st.sidebar.selectbox("Embarked",['S','C','Q'])
embarked_val = {'S': 1, 'C':2, 'Q':3}[embarked]

sex_val = 1 if sex== 'male' else 0

test = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex_val],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch':[parch],
    "Fare": [fare],
    'Embarked':[embarked_val]
})


if st.sidebar.button("Predict"):
    prediction = model.predict(test)
    st.success(f"Survival prediction: {prediction[0]}")

print(X.columns.tolist())
