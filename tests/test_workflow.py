import unittest,tempfile
from pathlib import Path
import pandas as pd
from data_ingestion import ingest
from model import train,predict
from logger import log_event,read_logs

class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.root=Path(cls.temp.name); cls.data=cls.root/'data'; cls.data.mkdir()
        pd.DataFrame([{'date':str(d.date()),'country':c,'price':100+i%30} for i,d in enumerate(pd.date_range('2020-01-01',periods=260)) for c in ['UK','USA']]).to_json(cls.data/'fixture.json',orient='records')
        cls.models=cls.root/'models'; cls.reports=cls.root/'reports'; cls.logs=cls.root/'logs.jsonl'
        train(cls.data,cls.models,cls.reports)
    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()
    def test_ingest(self): self.assertEqual(len(ingest(self.data)),520)
    def test_model(self):
        for country in ('all','UK'):
            self.assertGreater(predict(self.models,country,'2020-09-17')['prediction'],0)
    def test_unknown_country(self):
        with self.assertRaises(ValueError): predict(self.models,'missing','2020-09-17')
    def test_logger(self):
        path=self.root/'unit-log.jsonl'; log_event(path,{'request_type':'test'}); self.assertEqual(read_logs(path)[0]['request_type'],'test')
    def test_api(self):
        from app import create_app
        client=create_app({'TESTING':True,'DATA_DIR':self.data,'MODEL_DIR':self.models,'REPORT_DIR':self.reports,'LOG_PATH':self.logs}).test_client()
        for country in ('UK','all'):
            response=client.post('/predict',json={'country':country,'date':'2020-09-17'}); self.assertEqual(response.status_code,200); self.assertIn('prediction',response.json)
        self.assertEqual(client.post('/predict',json={}).status_code,400)
        self.assertEqual(client.get('/logfile').status_code,200)
        self.assertEqual(client.get('/health').status_code,200)
