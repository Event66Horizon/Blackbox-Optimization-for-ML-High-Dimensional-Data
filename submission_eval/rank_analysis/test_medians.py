from pathlib import Path
import os,tempfile,csv,math
import ranks as t
with tempfile.TemporaryDirectory(dir=t.HERE) as d:
 t.HERE=Path(d)
 p=t.HERE/'mock.csv'
 p.write_text('config_id,Ehr4,Ehr20,DHFR,TFBind8,TrpB\n'+''.join(f'{i},{i},{-i},{i},{-i},{i}\n' for i in range(64)))
 t.from_medians(p)
 assert [round(float(r['spearman'])) for r in csv.DictReader(open(t.HERE/'recomputed_from_medians.csv'))]==[1,-1,1,-1,1,-1]
 print('Verified six coefficients on artificial ranks')
