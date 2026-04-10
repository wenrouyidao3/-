FROM python:3.9

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

COPY . .

RUN python generate_data.py   
RUN python train.py           

EXPOSE 5000

CMD ["python", "app.py"]