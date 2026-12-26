#!/usr/bin/env python3
"""Điều phối huấn luyện và kiểm tra kết quả trên đồ thị có hướng. Chạy: python pipeline/run_training.py --out-dir run_output"""
from __future__ import annotations

from pathlib import Path
import argparse,csv,json,os,platform,subprocess,sys,time
SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE_ROOT / "models"), str(SOURCE_ROOT / "evaluation")]
from run_pipeline import validate_training_args
from summarize_results import build_report

# Giữ tên và vai trò file giữa kỳ, giữ --data-dir / --out-dir / --seeds / --jobs.
# [THAY-THẾ] GK có --resume; bản này chỉ nhận output mới/rỗng để không trộn kết quả.
# Bước 1 train; 2 kiểm tra; 3/4 phân tích/kiểm tra độ khó dương;
# 5/6 phân tích/kiểm tra ngưỡng; 7/8 xuất/kiểm tra bằng chứng proposal.
# completed=True chỉ sau đủ tám bước và bản tổng hợp được tạo thành công.
# Mã giữa kỳ nguyên văn được lưu ở cuối file dưới dạng chú thích.



# ==================== ĐIỀU PHỐI TÁM BƯỚC, LOG VÀ TRẠNG THÁI ====================
#!/usr/bin/env python3
# """G05 A.2 — chạy proposal và feedback: đồ thị có hướng, mẫu khó, GNN và kiểm toán.
# 
# Đứng tại thư mục gói đã giải nén:
#   python pipeline/run_training.py --edges data/BlueSky_dataset.csv \
#     --users-text data/users_text_4506.csv --midterm-dir text_assets \
#     --out run_output --seeds 42 43 44 --jobs 4
# Mỗi bước ghi log riêng; chỉ completed sau đủ kiểm tra. Không ghi đè output cũ.
# 
# [PROPOSAL: mục 1–10; Appendix3]
# TN1 so phương pháp/ablation; TN2 nhóm không có two-hop; TN3 ba seed;
# TN4 importance và FP/FN. Các kiểm tra teacher feedback là phần mở rộng BT1–BT4,
# không thay định nghĩa TN1–TN4 của proposal. Bước07/08 chỉ đọc model/điểm đã có.
# """

CODE=Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("A2_PROJECT_ROOT", CODE.parent)).expanduser().resolve()


def save_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')




# [CAU-TRUC CT11 | TONG HOP] [PROPOSAL: muc 9, 10; TN1-TN4]
# [GIU-NGUYEN] GK da tong hop metric/ablation/importance. Ham nay doc so da co.
# [CONG-THUC O02] delta_AP = AP(Fusion) - AP(baseline), chi so cung profile.
# mean = sum_seed(x_seed)/S; sample_std dung mau so S-1 khi S>=2.
# Khong dien so ky vong vao ket qua, khong goi AP la accuracy.
# H1 ho tro co dieu kien; H2 text tang nho/khong nhat quan. Mau am, ty le lop
# hoac graph thay doi thi AP khong con la phep so sanh chat luong thuan tuy.


# [GK-CU BEGIN root-01]
# Nguon GK: run_training.py:23-34; luu nguyen van, KHONG thuc thi.
# [THAY-THE] Dieu phoi/log duoc tach 8 buoc; GK da co stdout/stderr log, khong phai tinh nang lan dau.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# | def run_logged(command, log_path):
# |     """Hiện tiến độ trên màn hình và giữ nguyên stdout/stderr trong log UTF-8."""
# |     log_path.parent.mkdir(parents=True, exist_ok=True)
# |     with log_path.open('a', encoding='utf-8') as log_file:
# |         process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
# |                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
# |         for line in process.stdout:
# |             print(line, end='', flush=True)
# |             log_file.write(line)
# |             log_file.flush()
# |         if process.wait() != 0:
# |             raise subprocess.CalledProcessError(process.returncode, command)
# [GK-CU END root-01]
def run_step(out,name,script,args):
    command=[sys.executable,'-B','-X','utf8','-u',str(SOURCE_ROOT / script),*map(str,args)]
    print(f'[{name}] {script}',flush=True)
    env=os.environ.copy();env['PYTHONUTF8']='1';env['PYTHONDONTWRITEBYTECODE']='1'
    with (out/'logs'/f'{name}.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=CODE.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',env=env)
        for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        code=process.wait()
    if code:raise RuntimeError(f'{script} failed (exit {code}); see logs/{name}.log')


# [CAU-TRUC CT00 | DIEU PHOI] [PROPOSAL: muc 4, 8; Appendix 3]
# [PHÁT TRIỂN] Giữ tên run_training.py từ GK; bổ sung tám bước theo góp ý.
# GK co --resume; ban hien tai yeu cau output moi/rong, KHONG resume epoch.
# [CONG-THUC O01] completed = AND(ok_step_1, ..., ok_step_8, build_report_ok).
# Day la dieu kien hoan tat luong, khong phai cong thuc hoc may.
# Thu tu: train/evaluate -> verify -> positive audit -> verify positive
#         -> threshold audit -> verify threshold -> proposal export -> verify export.
# Hai buoc 07/08 chi doc model/diem da luu; khong fit hoac doi du doan.
# Tổ chức lại file không đổi protocol; lần chạy mới được xác nhận bằng run_status.json.
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DATA_ROOT/'data')
    p.add_argument('--edges',type=Path);p.add_argument('--users-text',type=Path)
    p.add_argument('--text-assets', '--midterm-dir', dest='midterm_dir',type=Path,default=DATA_ROOT/'text_assets')
    p.add_argument('--out','--out-dir',dest='out',type=Path,default=CODE.parent/'run_output')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--gnn-epochs',type=int,default=100);p.add_argument('--shuffle-repeats',type=int,default=5)
    a=p.parse_args(argv)
    a.edges=a.edges or a.data_dir/'BlueSky_dataset.csv'
    a.users_text=a.users_text or a.data_dir/'users_text_4506.csv'
    try:a=validate_training_args(a)
    except ValueError as error:p.error(str(error))
    a.edges=a.edges.resolve();a.users_text=a.users_text.resolve();a.midterm_dir=a.midterm_dir.resolve()
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'logs').mkdir()
    status={'completed':False,'seeds':a.seeds,'completed_steps':[],'version':'proposal-aligned-v4',
        'task':'directed static link reconstruction','temporal_text_provenance_verified':False}
    save_json(a.out/'run_status.json',status);started=time.perf_counter()
    results=a.out/'results';positive=a.out/'positive_audit_results';threshold=a.out/'threshold_audit_results'
    proposal=a.out/'proposal_evidence'
    training=['--edges',a.edges,'--users-text',a.users_text,'--text-assets',a.midterm_dir,
        '--out',results,'--seeds',*a.seeds,'--jobs',a.jobs,'--gnn-epochs',a.gnn_epochs,'--shuffle-repeats',a.shuffle_repeats]
    steps=[('01_train','models/run_pipeline.py',training),
        ('02_verify_results','evaluation/verify_results.py',['--stage','core','--results',results,'--jobs',a.jobs]),
        ('03_positive_audit','evaluation/summarize_results.py',['--stage','positive','--results',results,'--out',positive]),
        ('04_verify_positive','evaluation/verify_results.py',['--stage','positive','--results',results,'--out',positive]),
        ('05_threshold_audit','evaluation/summarize_results.py',['--stage','threshold','--results',results,'--out',threshold]),
        ('06_verify_threshold','evaluation/verify_results.py',['--stage','threshold','--results',results,'--out',threshold]),
        ('07_export_proposal','evaluation/summarize_results.py',['--stage','export','--results',results,'--positive-results',positive,'--out',proposal]),
        ('08_verify_proposal','evaluation/verify_results.py',['--stage','export','--results',results,'--positive-results',positive,'--out',proposal])]
    try:
        for name,script,arguments in steps:
            status['current_step']=name;save_json(a.out/'run_status.json',status)
            run_step(a.out,name,script,arguments);status['completed_steps'].append(name)
        build_report(a.out)
        status.update(completed=True,current_step='complete',seconds=time.perf_counter()-started,
            python=platform.python_version(),independent_checks_passed=True)
    except Exception as error:
        status.update(error=str(error),seconds=time.perf_counter()-started)
        save_json(a.out/'run_status.json',status);raise
    save_json(a.out/'run_status.json',status);print(f'COMPLETE: {a.out}',flush=True)


if __name__=='__main__':main()


# ============================================================================
# [GK-GOC DAY-DU] Nguồn giữa kỳ nguyên văn; toàn bộ bên dưới là chú thích.
# Tệp: run_training.py
# SHA256 nguồn: 84fbcf0b9701bffcfe180f7f256d3314df99affb4b36af31c43f7104818a29a8
# Không bỏ dấu # để bật chung thuật toán cũ với phần sau góp ý.
# ============================================================================
# #!/usr/bin/env python3
# """File chạy chính: điều phối thí nghiệm cho 4.506 tài khoản.
# 
# Chỉ cần chạy file này. Nó lần lượt gọi phần huấn luyện, phần kiểm tra
# và phần tổng hợp số liệu/biểu đồ. Nội dung báo cáo do nhóm tự viết.
# """
# import argparse
# import json
# import subprocess
# import sys
# from datetime import datetime
# from pathlib import Path
# 
# from run_pipeline import fingerprint
# from embedding_models import PIPELINE_VERSION
# 
# # Lấy thư mục chứa code để vẫn tìm đúng file phụ khi mở PowerShell ở nơi khác.
# HERE = Path(__file__).resolve().parent
# 
# 
# # [THAY ĐỔI 11 | nhật ký] Bổ sung lưu cả stdout/stderr theo từng seed và ghi nối
# # để giữ lịch sử lỗi/chạy tiếp. Việc lưu log không thay đổi cách tính mô hình.
# def run_logged(command, log_path):
#     """Hiện tiến độ trên màn hình và giữ nguyên stdout/stderr trong log UTF-8."""
#     log_path.parent.mkdir(parents=True, exist_ok=True)
#     with log_path.open('a', encoding='utf-8') as log_file:
#         process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
#                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
#         for line in process.stdout:
#             print(line, end='', flush=True)
#             log_file.write(line)
#             log_file.flush()
#         if process.wait() != 0:
#             raise subprocess.CalledProcessError(process.returncode, command)
# 
# 
# def main():
#     """Nhận tham số, chạy từng seed và gom kết quả vào một thư mục."""
#     # 1. Đọc lựa chọn từ lệnh chạy. Seed cố định giúp chạy lại cùng cách chia mẫu.
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'data')
#     parser.add_argument('--out-dir', type=Path)
#     parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
#     parser.add_argument('--jobs', type=int, default=4)
#     parser.add_argument('--resume', action='store_true', help='Reuse completed matching runs after verifying them')
#     args = parser.parse_args()
#     if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
#         parser.error('Seeds must be distinct nonnegative integers')
#     # 2. Kiểm tra hai đầu vào: quan hệ follow và văn bản đã gộp của nhóm.
#     edges = (args.data_dir / 'BlueSky_dataset.csv').resolve()
#     users = (args.data_dir / 'users_text_4506.csv').resolve()
#     for path in (edges, users):
#         if not path.is_file():
#             parser.error(f'Missing input file: {path}')
#     # 3. Mặc định mỗi lần chạy có thư mục riêng, đặt theo thời điểm chạy.
#     root = (args.out_dir or HERE / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
#     if root.exists() and any(root.iterdir()) and not args.resume:
#         parser.error('Output directory is not empty. Choose a new directory or explicitly use --resume.')
#     if any(path.is_relative_to(root) for path in (edges, users)):
#         parser.error('Output must be separate from source data')
#     root.mkdir(parents=True, exist_ok=True)
#     # Hash là dấu kiểm tra nội dung. Chỉ dùng lại kết quả nếu nguồn vẫn khớp.
#     expected_hashes = [fingerprint(path)['sha256'] for path in (edges, users)]
#     # Mỗi seed chạy đủ 3 bước trong run_pipeline.py: đồ thị/split -> đặc trưng
#     # -> huấn luyện/đánh giá. Giữ nguyên tập tài khoản và cấu hình đã bàn giao.
#     for seed in args.seeds:
#         output = root / f'seed{seed}'
#         manifest_path = output / 'split_manifest.json'
#         if args.resume and manifest_path.is_file():
#             # --resume chỉ tái sử dụng seed đã hoàn tất, không tiếp tục giữa lúc fit.
#             # [THAY ĐỔI 10] Kiểm tra thêm pipeline_version để không tái dùng
#             # kết quả của cấu hình embedding cũ trong lần chạy phiên bản mới.
#             manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
#             config = manifest['configuration']
#             if (config['node_scope'] != 'users-text' or config['expected_nodes'] != 4506 or
#                     manifest['seed'] != seed or config.get('graph_dim') != 32 or manifest.get('pipeline_version') != PIPELINE_VERSION or
#                     [item['sha256'] for item in manifest['sources']] != expected_hashes or
#                     'embedding_text' not in manifest.get('feature_groups', {})):
#                 raise ValueError(f'Seed {seed} does not match the current midterm protocol or inputs')
#             print(f'Resume: verify completed seed {seed}', flush=True)
#         else:
#             if output.exists() and any(output.iterdir()):
#                 raise ValueError(f'Incomplete output exists: {output}. Preserve it and use a new output directory.')
#             # Chạy bằng đúng Python hiện tại; -u giúp hiện tiến độ ngay lập tức.
#             command = [sys.executable, '-X', 'utf8', '-u', str(HERE / 'models/run_pipeline.py'),
#                        '--edges', str(edges), '--users-text', str(users),
#                        '--out-dir', str(output), '--seed', str(seed), '--jobs', str(args.jobs)]
#             run_logged(command, root / 'logs' / f'seed{seed}.log')
#         # run_logged dừng quy trình nếu file con trả mã lỗi, tránh gom kết quả dở.
#         run_logged([sys.executable, '-X', 'utf8', str(HERE / 'evaluation/verify_results.py'), str(output)],
#                    root / 'logs' / f'seed{seed}.log')
#     # 5. Tính mean/std và vẽ biểu đồ. Không tự viết báo cáo HTML/Word/PDF.
#     run_logged([sys.executable, '-X', 'utf8', str(HERE / 'evaluation/summarize_results.py'), str(root),
#                 '--seeds', *map(str, args.seeds)], root / 'logs' / 'summary.log')
#     print(f'Completed: {root}', flush=True)
#     return 0
# 
# 
# if __name__ == '__main__':
#     # Chỉ chạy main khi gọi file trực tiếp, không chạy khi file được import.
#     raise SystemExit(main())
