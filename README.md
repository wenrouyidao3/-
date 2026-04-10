# 电梯故障文本分类系统

## 🎯 项目简介
旨在利用自然语言处理技术解决电梯维保领域人工分类效率低、依赖经验的问题。通过微调预训练语言模型BERT，实现对非结构化工单文本的自动分类，将故障归类为**机械故障**、**电气故障**和**门系统故障**三大类，推动运维模式向数据驱动转型。

## 🧠 核心算法
- **模型架构**：基于HuggingFace的`bert-base-chinese`预训练模型进行微调（Fine-tuning）。
- **技术栈**：Python 3.9, PyTorch, Transformers, Scikit-learn, Pandas。
- **工作流**：数据构建与增强 -> 文本预处理 -> 模型训练与评估 -> 服务化部署。

## 🚀 快速开始
本项目的模型、数据及训练环境已通过Docker完全打包，可以“开箱即用”。

1.  **克隆仓库**
    ```bash
    git clone https://github.com/你的用户名/elevator-fault-classification.git
    cd elevator-fault-classification

2.  **一键构建与运行（Docker）**
   
    docker build -t elevator-classifier .   # 构建Docker镜像（会自动完成数据集生成和模型训练）(请确保你的电脑已安装并启动Docker)
    
    docker run -p 5000:5000 elevator-classifier  # 启动Flask API服务

3.  **测试API**
    新开一个终端，输入以下命令即可测试：

    $body = @{text="电梯运行时出现异常震动"} | ConvertTo-Json

    Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json; charset=utf-8" -Body $body

    返回结果示例:
    confidence predicted_label text
    ---------- --------------- ----
    0.99297779 机械故障        电梯运行时出现异常震动
