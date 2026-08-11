import joblib
import pandas as pd

class EnemyAIPredictor:
    def __init__(self, model_path='model/enemy_ai_model.pkl', action_mapping_path='model/action_mapping.pkl', state_mapping_path='model/state_mapping.pkl'):
        self.model = joblib.load(model_path)
        self.action_mapping = joblib.load(action_mapping_path)
        self.state_mapping = joblib.load(state_mapping_path)

    def predict_player_action(self, player_health, enemy_health, distance, enemy_state):
        enemy_state_encoded = self.state_mapping.transform([enemy_state])[0]
        input_data = pd.DataFrame([[player_health, enemy_health, distance, enemy_state_encoded]], 
                                  columns=['player_health', 'enemy_health', 'distance', 'enemy_state'])
        predicted_action_encoded = self.model.predict(input_data)[0]
        predicted_action = self.action_mapping.inverse_transform([predicted_action_encoded])[0]
        return predicted_action