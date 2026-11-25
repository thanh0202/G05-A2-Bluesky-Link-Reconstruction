#!/usr/bin/env python3
"""Chạy toàn bộ đồ án theo tám bước.
Bắt đầu đọc hàm main; file này gọi các phần khác và ghi log."""
from __future__ import annotations

from pathlib import Path
import argparse,csv,json,os,platform,subprocess,sys,time
from run_pipeline import validate_training_args
from summarize_results import build_report

CODE=Path(__file__).resolve().parent

def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

# Chạy một bước, vừa hiện tiến độ vừa ghi log; có lỗi thì dừng.
# [LOGIC] run_step
# Nhận tên một bước và các tham số, rồi gọi script bằng đúng Python đang dùng.
# Mỗi dòng tiến độ vừa hiện trên màn hình vừa được ghi vào log của bước đó.
# Nếu script trả mã lỗi, dừng chuỗi bước để tránh coi kết quả dở dang là hoàn tất.
def run_step(out,name,script,args):
    command=[sys.executable,'-B','-X','utf8','-u',str(CODE/script),*map(str,args)]
    print(f'[{name}] {script}',flush=True)
    env = os.environ.copy()
    env['PYTHONUTF8'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    with (out/'logs'/f'{name}.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=CODE.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',env=env)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code=process.wait()
    if code:
        raise RuntimeError(f'{script} failed (exit {code}); see logs/{name}.log')

# ĐIỂM BẮT ĐẦU: nhận tham số và gọi các bước theo thứ tự.
# [LOGIC] main
# Đầu vào: đường dẫn dữ liệu, nơi xuất, danh sách seed và ngân sách GNN.
# File này không trực tiếp học mô hình: nó gọi tám bước đã liệt kê trong steps.
# Mỗi bước thành công mới được thêm vào completed_steps; đủ cả chuỗi mới completed=True.
# Đầu ra: các thư mục kết quả, tám log và run_status.json cấp trên.
def main(argv=None):
    # Các tham số CLI cho biết lấy dữ liệu ở đâu và xuất lần chạy mới vào đâu.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=CODE.parent/'data')
    p.add_argument('--edges', type=Path)
    p.add_argument('--users-text', type=Path)
    p.add_argument('--midterm-dir',type=Path,default=CODE.parent/'text_assets')
    p.add_argument('--out','--out-dir',dest='out',type=Path,default=CODE.parent/'run_output')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--gnn-epochs', type=int, default=100)
    p.add_argument('--shuffle-repeats', type=int, default=5)
    a=p.parse_args(argv)
    a.edges=a.edges or a.data_dir/'BlueSky_dataset.csv'
    a.users_text=a.users_text or a.data_dir/'users_text_4506.csv'
    try:a=validate_training_args(a)
    except ValueError as error:p.error(str(error))
    a.edges = a.edges.resolve()
    a.users_text = a.users_text.resolve()
    a.midterm_dir = a.midterm_dir.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'logs').mkdir()
    status={'completed':False,'seeds':a.seeds,'completed_steps':[],'version':'proposal-aligned-v4',
        'task':'directed static link reconstruction','temporal_text_provenance_verified':False}
    save_json(a.out / 'run_status.json', status)
    started = time.perf_counter()
    results = a.out / 'results'
    positive = a.out / 'positive_audit_results'
    threshold = a.out / 'threshold_audit_results'
    proposal=a.out/'proposal_evidence'
    training=['--edges',a.edges,'--users-text',a.users_text,'--midterm-dir',a.midterm_dir,
        '--out',results,'--seeds',*a.seeds,'--jobs',a.jobs,'--gnn-epochs',a.gnn_epochs,'--shuffle-repeats',a.shuffle_repeats]
    # Danh sách này là thứ tự thực thi thật. Phân tích/kiểm tra dùng kết quả bước trước.
    steps=[('01_train','run_pipeline.py',training),
        ('02_verify_results','verify_results.py',['--stage','core','--results',results,'--jobs',a.jobs]),
        ('03_positive_audit','summarize_results.py',['--stage','positive','--results',results,'--out',positive]),
        ('04_verify_positive','verify_results.py',['--stage','positive','--results',results,'--out',positive]),
        ('05_threshold_audit','summarize_results.py',['--stage','threshold','--results',results,'--out',threshold]),
        ('06_verify_threshold','verify_results.py',['--stage','threshold','--results',results,'--out',threshold]),
        ('07_export_proposal','summarize_results.py',['--stage','export','--results',results,'--positive-results',positive,'--out',proposal]),
        ('08_verify_proposal','verify_results.py',['--stage','export','--results',results,'--positive-results',positive,'--out',proposal])]
    try:
        # Chạy tuần tự; bước trước lỗi thì không đánh dấu bước sau hoàn tất.
        for name,script,arguments in steps:
            status['current_step'] = name
            save_json(a.out / 'run_status.json', status)
            run_step(a.out, name, script, arguments)
            status['completed_steps'].append(name)
        build_report(a.out)
        status.update(completed=True,current_step='complete',seconds=time.perf_counter()-started,
            python=platform.python_version(),independent_checks_passed=True)
    except Exception as error:
        status.update(error=str(error),seconds=time.perf_counter()-started)
        save_json(a.out / 'run_status.json', status)
        raise
    save_json(a.out / 'run_status.json', status)
    print(f'COMPLETE: {a.out}', flush=True)

if __name__ == '__main__':
    main()
