import csv
import os

class DataCollector:
    def __init__(self, filename):
        self.filename = filename
        self.fieldnames = [
    'player_health',
    'enemy_health',
    'distance',
    'enemy_state',
    'player_action',
    'enemy_alive',
    'player_alive'
    ]
        self.create_file()
    def create_file(self):
        if not os.path.exists(self.filename):
            with open(self.filename, mode='w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=self.fieldnames)
                writer.writeheader()
    def log_data( self,
                player_health,
                enemy_health,
                distance,
                enemy_state,
                player_action,
                enemy_alive,
                player_alive):
        with open(self.filename, mode='a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=self.fieldnames)
            writer.writerow({
                'player_health': player_health,
                'enemy_health': enemy_health,
                'distance': distance,
                'enemy_state': enemy_state,
                'player_action': player_action,
                'enemy_alive': enemy_alive,
                'player_alive': player_alive
            })
