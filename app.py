import os,time
from datetime import date
from flask import Flask,request,jsonify
from model import train,predict
from logger import log_event,read_logs

def create_app(config=None):
    app=Flask(__name__)
    app.config.update(DATA_DIR=os.getenv('DATA_DIR','cs-train'),MODEL_DIR='models',REPORT_DIR='reports',LOG_PATH='logs/events.jsonl')
    if config: app.config.update(config)
    @app.get('/health')
    def health(): return jsonify(status='ok')
    @app.post('/train')
    def fit():
        try:
            result=train(app.config['DATA_DIR'],app.config['MODEL_DIR'],app.config['REPORT_DIR'])
            log_event(app.config['LOG_PATH'],{'request_type':'train','status':'ok'})
            return jsonify(results=result)
        except ValueError as exc: return jsonify(error=str(exc)),400
    @app.post('/predict')
    def forecast():
        start=time.perf_counter(); payload=request.get_json(silent=True)
        if not isinstance(payload,dict): return jsonify(error='JSON object required'),400
        try:
            country=payload['country']; target=payload['date']
            if not isinstance(country,str) or not isinstance(target,str): raise ValueError('country and date must be strings')
            date.fromisoformat(target)
            result=predict(app.config['MODEL_DIR'],country,target)
            log_event(app.config['LOG_PATH'],{'request_type':'predict',**result,'runtime':time.perf_counter()-start})
            return jsonify(result)
        except (KeyError,ValueError,TypeError) as exc: return jsonify(error=str(exc)),400
        except FileNotFoundError: return jsonify(error='Train model first'),503
    @app.get('/logfile')
    def logs(): return jsonify(read_logs(app.config['LOG_PATH']))
    return app

if __name__=='__main__': create_app().run(host='0.0.0.0',port=8080)
