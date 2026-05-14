import numpy as np
from typing import Tuple

class MazeEnvironment:
    def __init__(self, size: int = 8):
        self.size = size
        self.maze = None
        self.start = (1, 1)
        self.goal = (size - 2, size - 2)
        self.agent_pos = None
        self.steps_taken = 0
        self.max_steps = 200
        
        # Награды
        self.reward_goal = 100
        self.reward_step = -1
        self.reward_wall = -10  # Изменено с -50 на -10 для лучшего обучения
        
        # Действия: 0-вверх, 1-вниз, 2-влево, 3-вправо
        self.actions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }
        
        self._generate_maze()
        
    def _generate_maze(self):
        """Генерация простого лабиринта"""
        self.maze = np.zeros((self.size, self.size), dtype=int)
        
        # Стены по краям
        self.maze[0, :] = 1
        self.maze[-1, :] = 1
        self.maze[:, 0] = 1
        self.maze[:, -1] = 1
        
        # Простой коридор для обучения
        for i in range(1, self.size - 1):
            if i % 2 == 0 and i != self.size - 2:
                self.maze[i, 1:self.size-1] = 1
                self.maze[i, i] = 0
        
        # Очищаем путь от старта до цели
        for i in range(1, self.size - 1):
            self.maze[i, i] = 0
        
        # Устанавливаем старт и цель
        self.maze[self.start[0], self.start[1]] = 2
        self.maze[self.goal[0], self.goal[1]] = 3
    
    def reset(self) -> Tuple[int, int]:
        """Сброс среды"""
        self.agent_pos = list(self.start)
        self.steps_taken = 0
        return tuple(self.agent_pos)
    
    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        """Выполнение действия"""
        dy, dx = self.actions[action]
        new_y = self.agent_pos[0] + dy
        new_x = self.agent_pos[1] + dx
        
        # Проверка выхода за границы или стены
        if (new_y < 0 or new_y >= self.size or 
            new_x < 0 or new_x >= self.size or 
            self.maze[new_y, new_x] == 1):
            return tuple(self.agent_pos), self.reward_wall, False
        
        # Перемещение
        self.agent_pos = [new_y, new_x]
        self.steps_taken += 1
        
        # Проверка достижения цели
        if (self.agent_pos[0], self.agent_pos[1]) == self.goal:
            return tuple(self.agent_pos), self.reward_goal, True
        
        # Проверка максимальных шагов
        if self.steps_taken >= self.max_steps:
            return tuple(self.agent_pos), self.reward_step, True
        
        return tuple(self.agent_pos), self.reward_step, False
    
    def render(self):
        """Визуализация для pygame"""
        render_maze = self.maze.copy()
        y, x = self.agent_pos
        render_maze[y, x] = 4
        return render_maze