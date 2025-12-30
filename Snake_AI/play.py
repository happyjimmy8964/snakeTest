import pickle
import neat
import os
import pygame as pg
import snake  # 匯入原本的 snake.py 以使用其中的遊戲邏輯

def play_best():
    # 1. 載入設定檔 (為了重建神經網路結構)
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, 'config-feedforward.txt')
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                                neat.DefaultSpeciesSet, neat.DefaultStagnation,
                                config_path)

    # 2. 檢查並載入最佳模型
    if not os.path.exists("best.pickle"):
        print("錯誤：找不到 best.pickle 檔案。請先執行 snake.py 進行訓練。")
        return

    print("正在載入最佳模型...")
    with open("best.pickle", "rb") as f:
        winner = pickle.load(f)

    # 3. 建立神經網路
    winner_net = neat.nn.FeedForwardNetwork.create(winner, config)

    # 4. 初始化遊戲視窗
    # 使用 snake.py 定義的寬高
    win = pg.display.set_mode((snake.total_width, snake.height))
    pg.display.set_caption("Snake AI - 最佳模型重播")
    clock = pg.time.Clock()

    # 5. 開始遊戲迴圈 (這裡設定玩 10 場)
    for i in range(10):
        print(f"=== 正在進行第 {i+1} 場測試 ===")
        
        # 初始化蛇和食物
        # 位置設為 (0,0) 的偏移量，對應左邊第一個格子
        s = snake.Snake((5,5), pg.math.Vector2(0,0))
        snack = snake.Cube(snake.randomSnack(snake.rows, s))
        
        score = 0
        frame = 0
        run_game = True
        
        # 遊戲主迴圈
        while run_game:
            clock.tick(30) # 設定 FPS (數字越大速度越快)
            
            # 監聽退出事件
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    pg.quit()
                    return

            # AI 決策
            # 獲取視野輸入
            inputs = snake.vision(s, snack)
            # 神經網路輸出
            output = winner_net.activate(inputs)
            # 轉換為移動方向
            action = snake.getDirAction(s, output)
            s.move(action)

            # 判斷吃到食物
            if s.body[0].pos == snack.pos:
                s.addCube()
                score += 1
                snack = snake.Cube(snake.randomSnack(snake.rows, s))
                frame = 0 # 重置飢餓步數
            
            frame += 1
            
            # 判斷死亡條件
            dead = False
            # 1. 撞到身體
            if s.body[0].pos in list(map(lambda z:z.pos, s.body[1:])):
                dead = True
            # 2. 撞牆
            elif (s.head.pos[0] < s.offset.x or 
                  s.head.pos[0] > s.offset.x + s.rows - 1 or 
                  s.head.pos[1] > s.rows + s.offset.y - 1 or 
                  s.head.pos[1] < s.offset.y):
                dead = True
            # 3. 飢餓 (太久沒吃到食物)
            elif frame >= 100 and len(s.body) <= 5:
                dead = True
            elif frame >= (snake.rows * snake.rows / 2):
                dead = True
            
            if dead:
                print(f"第 {i+1} 場結束，得分: {score}")
                run_game = False
            
            # 更新全域最高分 (讓畫面顯示正確)
            if score > snake.highscore:
                snake.highscore = score

            # 繪製畫面 (使用 snake.py 的繪圖函式)
            snake.update_win_testwinners(win, [s], [snack], [score])

    print("測試結束")
    pg.quit()

if __name__ == "__main__":
    play_best()
