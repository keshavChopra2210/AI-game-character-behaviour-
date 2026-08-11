import sys, traceback

# Test 1: config imports
try:
    import config
    print('OK config')
except Exception as e:
    print('FAIL config:', e)

# Test 2: states
try:
    import pygame; pygame.init()
    from game.states import PATROL, CHASE, ATTACK, FLEE, JUMP, DEAD
    from game.player_states import IDLE, MOVE, JUMP as P_JUMP, DEAD as P_DEAD
    print('OK states')
except Exception as e:
    print('FAIL states:', e)

# Test 3: world
try:
    ground = pygame.Surface((64,64)); grass = pygame.Surface((64,64)); brick = pygame.Surface((64,64))
    from game.world import World
    w = World(ground, grass, brick, 0)
    w.set_level(1)
    w.set_level(2)
    print('OK world levels — level 2 platforms:', len(w.platforms))
except Exception as e:
    traceback.print_exc()
    print('FAIL world:', e)

# Test 4: player
try:
    from game.player import Player
    p = Player(300, 500)
    vec = p.get_state_vector()
    assert vec.shape == (6,), f'wrong shape {vec.shape}'
    print('OK player obs shape:', vec.shape)
except Exception as e:
    traceback.print_exc()
    print('FAIL player:', e)

# Test 5: enemy
try:
    from game.enemy import Enemy
    e = Enemy(900, 500, use_rl=False)
    vec = e.get_state_vector()
    assert vec.shape == (6,), f'wrong shape {vec.shape}'
    print('OK enemy obs shape:', vec.shape)
    print('OK enemy action map:', e.get_action_from_index(2))
except Exception as e:
    traceback.print_exc()
    print('FAIL enemy:', e)

# Test 6: data collector
try:
    from data.data_collector import DataCollector
    print('OK data_collector')
except Exception as e:
    print('FAIL data_collector:', e)

# Test 7: HUD
try:
    from game.hud import HUD
    print('OK hud')
except Exception as e:
    traceback.print_exc()
    print('FAIL hud:', e)

# Test 8: screens
try:
    from game.screens import draw_menu, draw_game_over
    print('OK screens')
except Exception as e:
    traceback.print_exc()
    print('FAIL screens:', e)

print('All import checks done.')
pygame.quit()
