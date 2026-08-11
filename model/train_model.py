import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

data=pd.read_csv('data/gameplay_data.csv')

action_mapping = LabelEncoder()
data['player_action'] = action_mapping.fit_transform(data['player_action'])

state_mapping = LabelEncoder()
data['enemy_state'] = state_mapping.fit_transform(data['enemy_state'])

X = data[['player_health', 'enemy_health', 'distance', 'enemy_state']]
Y = data['player_action']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, Y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(Y_test, predictions)
print(f"Model Accuracy: {accuracy:.2f}")

joblib.dump(model, 'model/enemy_ai_model.pkl')
joblib.dump(action_mapping, 'model/action_mapping.pkl')
joblib.dump(state_mapping, 'model/state_mapping.pkl')

print("Model saved as enemy_ai_model.pkl")