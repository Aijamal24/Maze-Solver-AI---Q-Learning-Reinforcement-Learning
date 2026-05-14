import numpy as np
from typing import List, Tuple
from agent import QLearningAgent
from environment import MazeEnvironment

class Trainer:
    def __init__(self, 
                 agent: QLearningAgent, 
                 env: MazeEnvironment,
                 episodes: int = 500):
        self.agent = agent
        self.env = env
        self.episodes = episodes
        self.rewards_per_episode = []
        self.successful_episodes = []
        self.epsilon_history = []
        
    def train(self, verbose: bool = True) -> Tuple[List[float], List[float], List[float]]:
        """Запуск процесса обучения"""
        print("=" * 50)
        print("НАЧАЛО ОБУЧЕНИЯ")
        print("=" * 50)
        
        for episode in range(self.episodes):
            state = self.env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action = self.agent.choose_action(state, training=True)
                next_state, reward, done = self.env.step(action)
                self.agent.update_q_value(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
            
            # Обновление epsilon
            self.agent.update_epsilon()
            
            # Сохранение статистики
            self.rewards_per_episode.append(total_reward)
            is_success = (state == self.env.goal)
            self.successful_episodes.append(1 if is_success else 0)
            self.epsilon_history.append(self.agent.epsilon)
            
            # Вывод прогресса
            if verbose and (episode + 1) % 50 == 0:
                success_rate = np.mean(self.successful_episodes[-50:]) * 100
                avg_reward = np.mean(self.rewards_per_episode[-50:])
                
                print(f"Эпизод {episode + 1}/{self.episodes}")
                print(f"  Успешность: {success_rate:.1f}%")
                print(f"  Средняя награда: {avg_reward:.2f}")
                print(f"  Epsilon: {self.agent.epsilon:.3f}")
                print("-" * 30)
        
        print("Обучение завершено!")
        print("=" * 50)
        
        # Сохранение Q-таблицы
        self.agent.save_q_table()
        
        return self.rewards_per_episode, self.successful_episodes, self.epsilon_history
    
    def test(self, num_episodes: int = 10) -> dict:
        """Тестирование обученного агента"""
        print("\n" + "=" * 50)
        print("ТЕСТИРОВАНИЕ")
        print("=" * 50)
        
        test_successes = 0
        test_steps = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            steps = 0
            done = False
            
            while not done:
                action = self.agent.choose_action(state, training=False)
                next_state, reward, done = self.env.step(action)
                state = next_state
                steps += 1
            
            is_success = (state == self.env.goal)
            if is_success:
                test_successes += 1
                test_steps.append(steps)
            
            print(f"Тест {episode + 1}: {'УСПЕХ' if is_success else 'НЕУДАЧА'} (шагов: {steps})")
        
        success_rate = (test_successes / num_episodes) * 100
        avg_steps = np.mean(test_steps) if test_steps else float('inf')
        
        print("-" * 30)
        print(f"Результаты тестирования:")
        print(f"  Успешность: {success_rate:.1f}%")
        print(f"  Среднее количество шагов: {avg_steps:.1f}")
        
        return {
            'success_rate': success_rate,
            'avg_steps': avg_steps,
            'successes': test_successes
        }