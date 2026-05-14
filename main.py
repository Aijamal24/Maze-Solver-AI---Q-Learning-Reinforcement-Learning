"""
Maze Solver AI - Обучение агента прохождению лабиринта с помощью Q-Learning.
"""

import pygame
import sys
import numpy as np
from environment import MazeEnvironment
from agent import QLearningAgent
from train import Trainer

# Константы
CELL_SIZE = 60
WINDOW_WIDTH = 600
WINDOW_HEIGHT = 650

COLORS = {
    0: (255, 255, 255),  # Путь - белый
    1: (0, 0, 0),        # Стена - черный
    2: (0, 255, 0),      # Старт - зеленый
    3: (255, 0, 0),      # Выход - красный
    4: (0, 100, 255)     # Агент - синий
}

class MazeGame:
    def __init__(self, env: MazeEnvironment, agent: QLearningAgent, trained: bool = False):
        pygame.init()
        
        self.env = env
        self.agent = agent
        self.trained = trained
        
        self.cell_size = CELL_SIZE
        self.width = env.size * self.cell_size
        self.height = env.size * self.cell_size
        
        self.screen = pygame.display.set_mode((self.width, self.height + 60))
        pygame.display.set_caption("Maze Solver AI - Q-Learning")
        
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 28)
        self.small_font = pygame.font.Font(None, 20)
        
    def draw_maze(self):
        """Отрисовка лабиринта"""
        render_maze = self.env.render()
        
        for i in range(self.env.size):
            for j in range(self.env.size):
                color = COLORS[render_maze[i, j]]
                rect = pygame.Rect(j * self.cell_size, i * self.cell_size, 
                                  self.cell_size - 1, self.cell_size - 1)
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, (100, 100, 100), rect, 1)
    
    def draw_info(self, steps: int, reward: float, episode: int, epsilon: float, successes: int):
        """Отображение информации"""
        info_y = self.height + 10
        
        pygame.draw.rect(self.screen, (50, 50, 50), (0, self.height, self.width, 60))
        
        info_texts = [
            f"Episode: {episode}",
            f"Steps: {steps}",
            f"Reward: {reward:.1f}",
            f"Epsilon: {epsilon:.3f}",
            f"Success: {successes}"
        ]
        
        for i, text in enumerate(info_texts):
            text_surface = self.small_font.render(text, True, (255, 255, 255))
            self.screen.blit(text_surface, (10 + i * 115, info_y + 5))
        
        mode_text = "MODE: TESTING" if self.trained else "MODE: TRAINING"
        mode_surface = self.font.render(mode_text, True, (255, 200, 0))
        self.screen.blit(mode_surface, (self.width - 250, info_y + 15))
    
    def run_episode(self, episode: int = 0, training: bool = True, delay: int = 30) -> tuple:
        """Запуск одного эпизода"""
        state = self.env.reset()
        total_reward = 0
        steps = 0
        done = False
        successes = 0
        
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
            
            action = self.agent.choose_action(state, training=training)
            next_state, reward, done = self.env.step(action)
            
            if training:
                self.agent.update_q_value(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done and state == self.env.goal:
                successes += 1
            
            self.screen.fill((50, 50, 50))
            self.draw_maze()
            self.draw_info(steps, total_reward, episode, 
                          self.agent.epsilon if training else 0, successes)
            pygame.display.flip()
            
            if not training:
                pygame.time.wait(delay)
            
            self.clock.tick(60)
        
        success = (state == self.env.goal)
        return total_reward, steps, success

def plot_simple_results(rewards, successes, epsilons):
    """Простое сохранение графиков без отображения"""
    import matplotlib
    matplotlib.use('Agg')  # Без GUI
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    
    axes[0].plot(rewards, color='blue', alpha=0.6)
    axes[0].set_title('Rewards per Episode')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(successes, color='green', alpha=0.7)
    axes[1].set_title('Success Rate per Episode')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Success (1=Win, 0=Loss)')
    axes[1].set_ylim([-0.1, 1.1])
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(epsilons, color='purple', linewidth=2)
    axes[2].set_title('Epsilon Decay')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Epsilon Value')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=100)
    plt.close()
    print("   Графики сохранены в 'training_results.png'")

def main():
    print("=" * 60)
    print("MAZE SOLVER AI - Q-LEARNING REINFORCEMENT LEARNING")
    print("=" * 60)
    
    MAZE_SIZE = 8
    EPISODES = 300
    TEST_EPISODES = 5
    
    print("\n[1/6] Создание лабиринта...")
    env = MazeEnvironment(size=MAZE_SIZE)
    print(f"      Размер: {MAZE_SIZE}x{MAZE_SIZE}")
    print(f"      Старт: {env.start}")
    print(f"      Выход: {env.goal}")
    
    print("\n[2/6] Инициализация Q-Learning агента...")
    agent = QLearningAgent(
        state_space=(MAZE_SIZE, MAZE_SIZE),
        action_space=4,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995
    )
    print(f"      Learning rate (α): {agent.learning_rate}")
    print(f"      Discount factor (γ): {agent.discount_factor}")
    
    print("\n[3/6] Начало обучения...")
    trainer = Trainer(agent, env, episodes=EPISODES)
    
    if agent.load_q_table():
        print("      Используем сохраненную модель")
        rewards_history = []
        success_history = []
        epsilon_history = []
    else:
        rewards_history, success_history, epsilon_history = trainer.train(verbose=True)
        
        print("\n[4/6] Сохранение графиков...")
        try:
            if rewards_history:
                plot_simple_results(rewards_history, success_history, epsilon_history)
        except Exception as e:
            print(f"      Ошибка сохранения графиков: {e}")
    
    print("\n[5/6] Тестирование обученного агента...")
    test_results = trainer.test(num_episodes=TEST_EPISODES)
    
    print("\n[6/6] Поиск оптимального пути...")
    best_path = agent.get_best_path(env.start, env.goal, env)
    if best_path and len(best_path) > 1:
        print(f"      Длина пути: {len(best_path)} шагов")
        print(f"      Путь: {best_path}")
    else:
        print("      Оптимальный путь не найден")
    
    print("\n" + "=" * 60)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 60)
    print(f"Всего эпизодов обучения: {EPISODES}")
    if hasattr(trainer, 'successful_episodes') and trainer.successful_episodes:
        total_successes = sum(trainer.successful_episodes)
        success_rate = (total_successes / len(trainer.successful_episodes)) * 100
        print(f"Успешных прохождений: {total_successes}/{EPISODES} ({success_rate:.1f}%)")
    print(f"Успешность тестирования: {test_results['success_rate']:.1f}%")
    if best_path:
        print(f"Длина оптимального пути: {len(best_path)} шагов")
    
    # ЗАПУСК ВИЗУАЛИЗАЦИИ
    print("\n" + "=" * 60)
    print("ВИЗУАЛЬНАЯ ДЕМОНСТРАЦИЯ")
    print("=" * 60)
    print("Запуск Pygame окна...")
    print("Нажмите ESC для выхода")
    
    game = MazeGame(env, agent, trained=True)
    
    # Демонстрация работы агента
    for episode in range(5):
        total_reward, steps, success = game.run_episode(episode, training=False, delay=50)
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"Demo {episode + 1}: {status} | Steps: {steps} | Reward: {total_reward:.1f}")
        pygame.time.wait(500)
    
    print("\nДемонстрация завершена!")
    print("Окно закроется через 3 секунды...")
    pygame.time.wait(3000)
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()