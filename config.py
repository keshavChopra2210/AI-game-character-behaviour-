# ─── Display ─────────────────────────────────────────────────────────────────
WIDTH  = 1200
HEIGHT = 800
FPS    = 60
BACKGROUND_COLOR = (135, 206, 235)

# ─── Physics ──────────────────────────────────────────────────────────────────
GRAVITY    = 0.5
JUMP_FORCE = -13

# ─── Player ───────────────────────────────────────────────────────────────────
PLAYER_SIZE         = 64
PLAYER_SPEED        = 5
PLAYER_COLOR        = (0, 200, 80)
PLAYER_HEALTH       = 100
PLAYER_DAMAGE       = 15
PLAYER_ATTACK_RANGE = 90
PLAYER_ATTACK_CD    = 30   # frames between attacks

# ─── Enemy ────────────────────────────────────────────────────────────────────
ENEMY_SIZE      = 64
ENEMY_SPEED     = 4
ENEMY_COLOR     = (220, 50, 50)
ENEMY_HEALTH    = 100
ENEMY_DAMAGE    = 12          # up from 10 — gives enemy a fighting chance
ENEMY_ATTACK_CD = 40          # down from 60 — enemy now attacks 1.5x/sec

CHASE_DISTANCE  = 350
ATTACK_DISTANCE = 80

# ─── Levels ───────────────────────────────────────────────────────────────────
MAX_LEVELS = 3

# ─── RL Hyperparameters ───────────────────────────────────────────────────────
GAMMA        = 0.99        # discount factor
LR           = 1e-3        # learning rate
EPSILON_START= 1.0
EPSILON_END  = 0.05
EPSILON_DECAY= 0.995       # multiplied each episode
BATCH_SIZE   = 64
MEMORY_SIZE  = 50_000
TARGET_UPDATE= 10          # update target network every N episodes
OBS_SIZE     = 12          # observation vector length
N_ACTIONS    = 5           # PATROL, CHASE, ATTACK, FLEE, JUMP

# ─── RL Reward shaping ────────────────────────────────────────────────────────
REWARD_HIT_PLAYER   =  5.0
REWARD_HIT_BY_PLAYER= -5.0
REWARD_WIN          =  20.0   # enemy kills player
REWARD_LOSE         = -10.0   # enemy dies
REWARD_STEP         = -0.01   # small time penalty
REWARD_ALIVE        =  0.1    # per-frame survival bonus
