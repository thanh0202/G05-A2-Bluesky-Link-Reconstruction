
"""Build the portable final A2 report from the project's checked results."""
import os
from pathlib import Path
from xml.sax.saxutils import escape
import csv
import json
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

root=Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
output=Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()/'BaoCao_moi.pdf'
if output.exists():
    raise FileExistsError("Chọn tên PDF mới để tránh ghi đè báo cáo.")
result=root/'results_final'
reference=root/'results_reference'/'results'
fonts=Path(r'C:\Windows\Fonts')
for name, filename in [('Text','segoeui.ttf'),('Strong','segoeuib.ttf'),('Em','segoeuii.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(fonts/filename)))
pdfmetrics.registerFontFamily('Text',normal='Text',bold='Strong',italic='Em',boldItalic='Strong')
blue=colors.HexColor('#164775')
navy=colors.HexColor('#142740')
ink=colors.HexColor('#172B43')
muted=colors.HexColor('#435B74')
line=colors.HexColor('#D9E4EE')
pale=colors.HexColor('#F1F6FA')
mint=colors.HexColor('#E5F5F0')
width,height=A4
margin=45
W=width-2*margin
story=[]

def style(name,font,size,lead,color=ink,after=6,before=0,keep=False):
    return ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,textColor=color,
                          spaceAfter=after,spaceBefore=before,keepWithNext=keep,
                          allowWidows=0,allowOrphans=0)

styles={
    'eyebrow':style('Eyebrow','Strong',9.5,14,blue,5),
    'title':style('Title','Strong',26,31,navy,11),
    'h1':style('H1','Strong',20,25,navy,9,0,True),
    'h2':style('H2','Strong',12.4,16.6,navy,4,9,True),
    'body':style('Body','Text',10.4,15.1,ink,6),
    'small':style('Small','Text',9.15,13.2,muted,5),
    'table':style('Table','Text',8.75,11.6,ink,0),
    'th':style('TableHeader','Strong',8.7,11.4,colors.white,0),
    'dense':style('Dense','Text',8.65,10.8,ink,0),
    'panel':style('Panel','Text',10.2,14.7,ink,0),
}

def p(t,k='body'):
    return Paragraph(t,styles[k])

def add(t,k='body'):
    story.append(p(t,k))

def h2(t):
    add(t,'h2')

def page(section,title,key):
    if story:
        story.append(PageBreak())
    add(section,'eyebrow')
    title_para=p(title,'h1')
    title_para.key=key
    title_para.label=title
    story.append(title_para)

def boxes(title, body):
    t=Table([[p(f'<b>{title}</b><br/>{body}','panel')]],colWidths=[W],hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),mint),('LINEBEFORE',(0,0),(0,0),2,blue),
        ('LEFTPADDING',(0,0),(-1,-1),11),('RIGHTPADDING',(0,0),(-1,-1),11),
        ('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
    story.extend([Spacer(1,3),t,Spacer(1,7)])

def table(headers, rows, widths, *, dense=False):
    mode = 'dense' if dense else 'table'
    grid=[[p(t,'th') for t in headers], *[[p(str(x),mode) for x in r] for r in rows]]
    pad=3.3 if dense else 5.1
    t=Table(grid, colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,pale]),
        ('LINEBELOW',(0,1),(-1,-1),0.4,line),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
        ('TOPPADDING',(0,0),(-1,-1),pad),('BOTTOMPADDING',(0,0),(-1,-1),pad),
    ]))
    story.extend([t,Spacer(1,6)])

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))

def fmt(x, n=4):
    return f'{float(x):.{n}f}'.replace('.',',')

def pct(x):
    return fmt(float(x)*100,2)+'%'

def signed(x,n=4):
    return f'{float(x):+.{n}f}'.replace('.',',').replace('-', '−')

def num(x):
    return f'{int(x):,}'.replace(',','.')

def one(loaded,**query):
    found=[row for row in loaded if all(str(row[k]) == str(v) for k,v in query.items())]
    if len(found)!=1: raise ValueError((query,len(found)))
    return found[0]

legacy=rows(reference/'metrics_summary.csv')
rank_public=rows(reference/'ranking_summary.csv')
rank=rows(result/'paired_ranking'/'aggregate.csv')
coverage=rows(result/'paired_ranking'/'coverage_summary.csv')
svd=rows(result/'svd'/'classification_summary.csv')
svd_seed=rows(result/'svd'/'per_seed_metrics.csv')
times=json.loads((result/'temporal_scope.json').read_text(encoding='utf-8-sig'))
extension_status=json.loads((result/'run_status.json').read_text(encoding='utf-8-sig'))
legacy_status=json.loads((root/'results_reference'/'run_status.json').read_text(encoding='utf-8-sig'))
assert extension_status['completed'] and legacy_status['completed']
assert len(legacy)==32 and len(svd)==18 and len(rank)==80
n_total=times['raw']['relation_rows']
n_targets=times['raw']['targets_with_relation_rows']
n_cohort=times['cohort']['accounts']
n_edges=times['cohort']['distinct_directed_edges']
n_dyads=times['cohort']['distinct_dyads']
new=one(svd,profile='joint_matched',method='SVD_Fusion_RF')
old=one(svd,profile='joint_matched',method='Fusion_RF')
no_text=one(svd,profile='joint_matched',method='Structure_DirectedSVD_RF')
delta=float(new['average_precision_mean'])-float(old['average_precision_mean'])
delta_text=float(new['average_precision_mean'])-float(no_text['average_precision_mean'])
new_ap=fmt(new['average_precision_mean'])
assert n_total==4146190 and n_targets==6972 and n_cohort==4506 and n_edges==28509 and n_dyads==17833
f_rank=one(rank,model='Fusion_RF',metric='precision_at_1')
r_count=sum(int(r['eligible_sources']) for r in coverage)

extra_dir = result / "top_k"
extra = rows(extra_dir / "classification_summary.csv")
top = rows(extra_dir / "ranking_summary.csv")
checkpoints = rows(extra_dir / "gae_checkpoints.csv")
top_status = json.loads((extra_dir / "run_status.json").read_text(encoding="utf-8-sig"))
assert top_status["completed"] and top_status["twohop_replay_verified"]
def ranking_value(key, ratio, metric):
    data = top
    return float(one(data, profile=f"ratio{ratio}", model=key)[metric + "_mean"])
def hard_ap(method):
    return float(one(extra, profile="joint_matched", method=method)["average_precision_mean"])
def p10(key):
    return ranking_value(key, 100, "precision_at_10")

# Sơ đồ và biểu đồ được vẽ trực tiếp từ dữ liệu trong gói.
from reportlab.graphics.shapes import Drawing, Rect, Line, String, Polygon
def flow():
    fig=Drawing(W,82)
    for i,(a,b) in enumerate([("Chia dyad","Ẩn cả hai hướng"),("Context","Tạo đặc trưng"),("Train và validation","Học và chọn mô hình"),("Test","Chấm cạnh và top-K")]):
        x=i*(W+12)/4
        w=(W-36)/4
        fig.add(Rect(x,22,w,43,rx=4,ry=4,fillColor=pale if i<3 else mint,strokeColor=line))
        fig.add(String(x+w/2,48,a,fontName='Strong',fontSize=9,fillColor=navy,textAnchor='middle'))
        fig.add(String(x+w/2,33,b,fontName='Text',fontSize=8.45,fillColor=ink,textAnchor='middle'))
        if i<3:
            fig.add(Line(x+w,43,x+w+10,43,strokeColor=blue))
            fig.add(Polygon([x+w+7,46,x+w+11,43,x+w+7,40],fillColor=blue,strokeColor=blue))
    fig.add(String(0,5,"Hình 1. Chỉ phần context được dùng để tạo đặc trưng mạng. Nhãn test được giữ riêng để đánh giá.",fontName="Text",fontSize=9,fillColor=muted))
    return fig

def chart():
    fig=Drawing(W,104)
    teal=colors.HexColor("#007763")
    for x,name,col in [(133,"Structural LR",blue),(245,"SVD Fusion RF",teal)]:
        fig.add(Rect(x,89,9,9,fillColor=col,strokeColor=None))
        fig.add(String(x+14,89,name,fontName="Strong",fontSize=8.9,fillColor=ink))
    for i,(key,desc) in enumerate([('random','Âm ngẫu nhiên'),('matched','Âm ghép')]):
        y=67-34*i
        fig.add(String(0,y-5,desc,fontName="Strong",fontSize=9.2,fillColor=navy))
        for j,(m,c) in enumerate([(lr_key,blue),(rf_key,teal)]):
            value=paired(m,100,"precision_at_10",key)
            length=(W-155)*value/0.15
            fig.add(Rect(110,y-13*j,length,10,fillColor=c,strokeColor=None))
            fig.add(String(115+length,y-13*j+1,fmt(value),fontName="Text",fontSize=8.7,fillColor=ink))
    fig.add(String(0,3,"Hình 2. P@10 ở tỷ lệ 1:100, trung bình ba seed. Hai thanh trong mỗi nhóm dùng chung danh sách ứng viên.",fontName="Text",fontSize=8.9,fillColor=muted))
    return fig

# Page 1
add('BÁO CÁO CUỐI KỲ  /  IS353 SOCIAL NETWORK ANALYSIS','eyebrow')
add('Khôi phục liên kết trong<br/>mạng Bluesky có hướng','title')
add('Nhóm 05 · Mã đề tài A.2 · Giảng viên hướng dẫn Trần Hưng Nghiệp','small')
hard_dir=result/"hard_ranking"
comp=rows(hard_dir/"comparison.csv")
rates=rows(hard_dir/"difficulty.csv")
win_rows=rows(hard_dir/"lr_comparison.csv")
groups=rows(hard_dir/"hits_by_group.csv")
class_checks=rows(hard_dir/"classification_difficulty.csv")
import statistics
def paired(name, ratio=100, metric="precision_at_10", mode="matched"):
    return float(one(comp,profile=f"ratio{ratio}",model=name)[metric+"_"+mode])
def avg_rate(ratio,key):
    return statistics.mean(float(r[key]) for r in rates if r['profile']==f'ratio{ratio}')
def stat_sum(ratio,key):
    return sum(int(r[key]) for r in rates if r['profile']==f'ratio{ratio}')
def group_hits(model,lower):
    return fmt(one(groups,mode="random",model=model,lower=lower)["mean_hits_10"],3)
lr_key="Structural_LR"
rf_key="SVD_Fusion_RF"
lr_p=paired(lr_key)
rf_p=paired(rf_key)

h2('A. Thông tin nhóm')
add('Đề tài đăng ký <b>Predicting Future Friendships in Social Networks</b>. Báo cáo này đánh giá khả năng tìm lại quan hệ follow bị ẩn trong bộ dữ liệu Bluesky đã quan sát.')
add('Nhóm 05 · Mã đề tài A.2 · Học phần IS353 Social Network Analysis')
h2('Tóm tắt')
add(f'Nhóm khảo sát <b>{num(n_cohort)} tài khoản</b> và <b>{num(n_edges)} cạnh follow</b>. Cả hai chiều của một cặp tài khoản cùng thuộc một phần dữ liệu. Trên ba lần chia, nhóm so sánh 24 phương án phân loại. Với âm ghép và âm đảo chiều, SVD Fusion RF đạt AP <b>{new_ap}</b>, SVD Fusion XGBoost đạt <b>{fmt(hard_ap("SVD_Fusion_XGB"))}</b> và GAE Fusion RF đạt <b>{fmt(hard_ap("GAE_Fusion_RF"))}</b>.')
add(f'Khi xếp hạng theo từng tài khoản với tỷ lệ mục tiêu 1:100, Structural LR đạt Precision@10 <b>{fmt(p10("Structural_LR"))}</b>, SVD Fusion RF đạt <b>{fmt(p10("SVD_Fusion_RF"))}</b> và SVD Fusion XGBoost đạt <b>{fmt(p10("SVD_Fusion_XGB"))}</b>. Thứ tự các mô hình thay đổi theo mục tiêu đánh giá và cách chọn ứng viên.')
add(f'<b>Kiểm chứng với âm khó.</b> Khi ghép đích theo cấu trúc và văn bản ở tỷ lệ 1:100, P@10 của Structural LR còn {fmt(lr_p)} và SVD Fusion RF còn {fmt(rf_p)}. Khoảng cách giữa hai mô hình thu hẹp. Ở tỷ lệ 1:10 với âm khó, SVD Fusion RF dẫn đầu về MRR trong 10 mô hình chính.')
h2('B. Nội dung và câu hỏi nghiên cứu')
add('<b>RQ1.</b> Khi giữ nguyên cách chia, các mô hình cấu trúc, Fusion, GNN, SVD và GAE chấm cạnh bị ẩn khác nhau thế nào? <b>RQ2.</b> Văn bản giúp bao nhiêu, đặc biệt khi thiếu đường hai bước? <b>RQ3.</b> Khi âm khó hơn, chất lượng gợi ý và tỷ lệ báo nhầm thay đổi ra sao?')
boxes('Phạm vi kết luận','Các kết quả mô tả khôi phục cạnh follow có hướng trong cohort đã chọn. Đánh giá quan hệ tương lai cần mốc tạo cạnh hoặc nhiều snapshot có thể so sánh và đặc trưng được tạo trước mốc dự đoán.')

# Page 2
page('DỮ LIỆU VÀ THIẾT KẾ','1. Dữ liệu, dyad và mẫu âm','data')
h2('1.1. Dựng đồ thị có hướng')
add('Nguồn quan hệ là BlueSkyRelationships [6]. Cột handleSeguidor là người theo dõi, cột handle là đích. Giữa kỳ 1 gộp hai chiều thành 17.833 cạnh vô hướng. Bản có hướng giữ 10.676 dyad hai chiều và 7.157 dyad một chiều, tổng 28.509 cạnh. Phần văn bản dùng cùng cohort 4.506 tài khoản và vector SBERT đã lưu.')
h2('1.2. Chia theo dyad và kiểm tra rò rỉ')
add('Dyad là cặp hai tài khoản không xét thứ tự khi quyết định phần chia. Nếu An và Bình thuộc test, cả An → Bình lẫn Bình → An đã quan sát đều được giữ ngoài context. Code vẫn giữ hướng và nhãn riêng của mỗi cạnh. Một đường gián tiếp như An → Chi → Bình có thể còn trong context.')
table(['Phần','Dyad','Cạnh dương seed 42','Vai trò'],[
    ('Context','9.986','15.979','Phần đồ thị để tạo đặc trưng và biểu diễn'),
    ('Train','2.497','3.976','Học bộ phân loại'),
    ('Validation','2.674','4.285','Chọn cấu hình và ngưỡng'),
    ('Test','2.676','4.269','Chấm các cạnh giữ lại'),
],[93,58,111,W-262])
h2('1.3. Hai bộ đánh giá có cùng dương và âm đảo chiều')
add('Mẫu dương mang nhãn 1 khi hướng follow đã được quan sát. Mẫu âm mang nhãn 0 khi hướng đó chưa quan sát trong snapshot. Âm đảo chiều lấy Bình → An khi chỉ quan sát An → Bình. Với âm từ dyad chưa nối, cả hai chiều đều vắng trong snapshot.')
add('Âm ngẫu nhiên được lấy từ các dyad chưa nối. Âm ghép giữ nguyên nguồn, ưu tiên cùng trạng thái có hoặc không có đường hai bước, rồi chọn đích gần về bậc vào, số đường hai bước và cosine. Nếu thiếu ứng viên phù hợp, code ghi lượt dự phòng. Seed 42 có 4.269 dương, 4.269 âm thuộc dyad chưa nối và 1.083 âm đảo chiều trong mỗi bộ test.')
boxes('Kiểm toán FechaHora',f'<b>{num(n_total)} dòng</b> thuộc <b>{num(n_targets)} đích</b>. Mỗi đích có đúng một giá trị FechaHora, kể cả khi có nhiều người theo dõi. Trong cohort có 3.946 đích có cạnh và cũng chỉ có một mốc mỗi đích. Dấu hiệu phù hợp với thời điểm thu thập theo đích. File không có cột được xác nhận là thời điểm tạo quan hệ.')

story.append(flow())
# Page 3
page('PHƯƠNG PHÁP','2. Các thuật toán và mô hình','methods')
h2('2.1. Quy tắc chấm điểm và Fusion RF')
add('Với cạnh u → v, mỗi nút trung gian w phải xuất hiện trong cả tập tài khoản u follow và tập tài khoản follow v. Từ phần giao này, TwoHop đếm số nút trung gian. Jaccard chia số nút trung gian cho kích thước hợp. Adamic-Adar cộng 1/ln(tổng bậc), Resource Allocation cộng 1/tổng bậc. Preferential Attachment dùng bậc ra của u nhân bậc vào của v. Năm chỉ số này cộng hai bậc của nguồn và đích tạo 7 đặc trưng cấu trúc.')
add('Random làm mốc điểm ngẫu nhiên. Reverse Edge Control chấm 1 nếu thấy v → u trong context và bằng 0 nếu chiều ngược vắng. Cosine SBERT đo độ giống văn bản từ hai vector nút 384 chiều [2].')
add('DirectedWalk đi theo cạnh ra trong context, học vector nguồn và đích riêng, mỗi vector 32 chiều. Mỗi cặp nhận 32 tích và 32 hiệu tuyệt đối giữa vector nguồn của u với vector đích của v [1]. Fusion RF ghép <b>7 cấu trúc + 64 DirectedWalk + 3 text = 74 chiều</b>. Text gồm cosine và hai cờ có văn bản.')
h2('2.2. Directed GraphSAGE')
add('Baseline GNN xây vector nút từ 384 chiều SBERT, log(1 + bậc ra) và log(1 + bậc vào). Hai lớp tổng hợp riêng nút hiện tại, hàng xóm đi vào và hàng xóm đi ra. Bộ chấm chiếu u và v theo vai trò nguồn và đích, rồi tính điểm bằng tích vô hướng đã chia theo căn số chiều ẩn. Chọn checkpoint theo AP validation. Ba seed chọn hidden 64 với epoch 91, 100 và 99 [3]. Seed 43 chạm trần 100 epoch, nên chưa thể xác nhận hội tụ.')
h2('2.3. Bốn phương án Directed SVD')
add('Xây ma trận kề A từ context, hàng là nguồn và cột là đích. Phân rã xấp xỉ hạng 32 [8] thành A ≈ UΣVᵀ. Tạo bảng nguồn S = U√Σ và bảng đích T = V√Σ. Điểm gần đúng cho u → v là tích vô hướng của S[u] với T[v]. Tích theo chiều và hiệu tuyệt đối tạo 64 đặc trưng cặp như cách ghép DirectedWalk.')
table(['Phương án bổ sung','Đầu vào và bộ chấm'],[
    ('DirectedSVD Dot','Tích vô hướng giữa vector nguồn và đích, không fit bộ phân loại.'),
    ('DirectedSVD LR','64 đặc trưng cặp SVD và Logistic Regression.'),
    ('Structure + DirectedSVD RF','7 cấu trúc và 64 SVD, tổng 71 chiều, Random Forest.'),
    ('SVD Fusion RF','7 cấu trúc, 64 SVD và 3 text, tổng 74 chiều, Random Forest.'),
],[177,W-177])
h2("2.4. Graph Autoencoder có hướng và XGBoost")
add("Biến thể GAE có hướng của nhóm [9] học hai vector 32 chiều cho mỗi tài khoản. Phía nguồn tổng hợp các đích mà tài khoản theo dõi, phía đích tổng hợp những người theo dõi tài khoản đó. Mỗi phía ghép vector riêng với trung bình hàng xóm, chiếu tuyến tính, dùng tanh rồi chuẩn hóa. Điểm u → v bằng 6 lần tích vô hướng giữa vector nguồn u và vector đích v. Đảo chiều sẽ dùng hai vector khác.")
add("Ba biến thể Fusion mới giữ 7 đặc trưng cấu trúc và 3 cột văn bản. Nhóm ghép 64 đặc trưng GAE với RF hoặc XGBoost, đồng thời thử XGBoost trên cùng 74 đặc trưng của SVD Fusion RF.")

# Page 4
page('THỰC NGHIỆM','3. Kế hoạch và cách chấm','protocol')
h2('3.1. Thí nghiệm kế thừa và bước bổ sung')
table(['Nhóm thực nghiệm','Câu hỏi hoặc cách kiểm tra','Đầu ra'],[
    ('TN1 · So sánh và ablation','So các phương án trên cùng cặp, sau đó bỏ lần lượt cấu trúc, biểu diễn đồ thị hoặc văn bản.','Kết quả phân loại'),
    ('TN2 · Cặp thiếu cấu trúc','Đo giá trị của text khi không có đường u → w → v và trong nhóm cả hai tín hiệu yếu.','Bảng phân nhóm'),
    ('TN3 · Độ ổn định','Lặp seed 42, 43, 44 rồi tổng hợp trung bình và độ lệch chuẩn mẫu.','Kết quả từng seed'),
    ('TN4 · Phân tích sai số','Đọc tổng importance theo nhóm và các ví dụ báo nhầm hoặc bỏ sót.','Bảng lỗi, importance'),
    ('BT1–BT3 · Đối chứng','Kiểm tra dyad và xáo nhãn, thay độ khó mẫu âm, chạy baseline GraphSAGE và chấm đúng chiều.','Audit và đối chứng'),
    ('BT4 · Ranking và ngưỡng','Xếp hạng ứng viên 1:10 và 1:100. So ngưỡng F1, BA và FPR10.','Ranking và ngưỡng'),
    ('CK1 · Kiểm toán thời gian','Đếm số timestamp theo tài khoản đích ở dữ liệu gốc và cohort.','temporal_scope.json'),
    ('CK2 · Directed SVD','Thêm bốn bộ chấm trên cùng split, kiểm tra nhãn rồi fit/chọn trên train/validation.','svd/'),
    ('CK3 · Xếp hạng danh sách ngắn','Giữ dương và âm đảo chiều theo nguồn, cân số âm giữa hai bộ rồi đo độ nhạy.','paired_ranking/'),
    ('CK4 · GAE và XGBoost','So sánh bốn phương án mới ở phân loại và xếp hạng top 10, top 20 trên cùng tập ứng viên.','results_final/top_k/'),
    ("CK5 · Ranking âm khó","Huấn luyện LR rút gọn. Ghép âm cùng nguồn và đối chiếu 1:10, 1:100 theo từng truy vấn.","hard_ranking/"),
],[138,253,W-391])
h2('3.2. Chọn mô hình và chỉ số')
add('LR thử C = 0,1 / 1 / 10, chuẩn hóa bằng train. RF thử min_samples_leaf = 2 / 8, 160 cây, độ sâu tối đa 16 và max_features = sqrt [4]. SVD dùng rank 32, 12 vòng lặp ngẫu nhiên và seed của split. Trên tập validation, chọn cấu hình có AP cao nhất rồi chọn ngưỡng tối đa hóa F1. Hai bộ test dùng cùng mô hình và ngưỡng.')
add('<b>AP</b> tổng hợp precision theo các mức recall khi xếp điểm [5]. <b>AUC</b> đo xác suất xếp một dương cao hơn một âm, tính nửa điểm khi hòa. <b>F1</b> gộp precision và recall tại một ngưỡng. <b>FPR</b> là tỷ lệ cặp âm bị báo có cạnh. <b>Precision@K</b> hỏi có bao nhiêu gợi ý đúng trong K vị trí đầu.')
h2("3.3. Huấn luyện và kiểm tra CK4")
add("GAE tái tạo cạnh context bằng loss logistic. Cạnh dương có trọng số 1/2, âm đảo chiều và âm lấy mẫu mỗi nhóm 1/4. Khi lấy âm, nhóm chặn cả hai chiều của các cặp train, validation, test và mọi ứng viên xếp hạng. Sau 128 lần thử đích mà không tìm được cặp hợp lệ, nhóm lấy lại cả nguồn lẫn đích. Vì vậy nhóm huấn luyện lại GAE và dùng cùng một mô hình cho cả phân loại và xếp hạng trong mỗi seed.", "small")
epochs = ", ".join(r["best_epoch"] for r in checkpoints)
add(f"GAE dùng AdamW, tốc độ học 0,01 và dropout 0,10. Các seed 42, 43, 44 chọn epoch {epochs}. Seed 42 chạm giới hạn 180 epoch nên chưa xác nhận hội tụ. XGBoost [10] thử độ sâu 3 và 6, 180 cây, tốc độ học 0,05. Khi xếp hạng, nhóm sắp xếp theo điểm liên tục của mô hình.", "small")

# Page 5
page('KẾT QUẢ PHÂN LOẠI','4. Điểm của 24 phương án','classification')
names=[
('Random','Random'),('Directed_TwoHop','Directed TwoHop'),('Directed_Jaccard','Directed Jaccard'),
('Directed_AdamicAdar','Directed Adamic-Adar'),('PA_OutIn','Preferential Attachment Out-In'),
('Directed_RA','Directed Resource Allocation'),('Text_SBERT','Cosine SBERT'),
('Reverse_Edge_Control','Reverse Edge Control'),('Structural_LR','Structural LR'),
('Structural_RF','Structural RF'),('DirectedWalk_LR','DirectedWalk LR'),
('Structure_DirectedWalk_RF','Structure + DirectedWalk RF'),('Structure_Text_RF','Structure + Text RF'),
('DirectedWalk_Text_RF','DirectedWalk + Text RF'),('Fusion_RF','Fusion RF'),('Directed_GraphSAGE','Directed GraphSAGE'),
('DirectedSVD_Dot','DirectedSVD Dot'),('DirectedSVD_LR','DirectedSVD LR'),
('Structure_DirectedSVD_RF','Structure + DirectedSVD RF'),('SVD_Fusion_RF','SVD Fusion RF')]
names.extend([("DirectedGAE_Dot","GAE có hướng · tích vô hướng"),
              ("GAE_Fusion_RF","GAE Fusion RF"),
              ("SVD_Fusion_XGB","SVD Fusion XGBoost"),
              ("GAE_Fusion_XGB","GAE Fusion XGBoost")])
table_values=[]
for i,(key,name) in enumerate(names):
    data, id_field = (legacy, "model") if i < 16 else (svd if i < 20 else extra, "method")
    soft=one(data,profile='random',**{id_field:key})
    hard=one(data,profile='joint_matched',**{id_field:key})
    sd_field='average_precision_std' if i<16 else 'average_precision_sd'
    label=escape(name)
    if i in (14,19,22):
        label=f'<b>{label}</b>'
    table_values.append((label,fmt(soft['average_precision_mean']),fmt(hard['average_precision_mean'])+' ± '+fmt(hard[sd_field]),fmt(hard['roc_auc_mean']),fmt(hard['f1_mean'])))
add('Âm ngẫu nhiên và âm ghép đều kèm âm đảo chiều. AUC và F1 ở hai cột cuối thuộc bộ test âm ghép. AP là trung bình ba seed. Dấu ± chỉ độ lệch chuẩn mẫu.', 'small')
table(['Phương án','AP ngẫu nhiên','AP ghép ± SD','AUC ghép','F1 ghép'],table_values,[199,74,109,65,W-447],dense=True)
add(f'<b>Kết quả CK2.</b> AP của SVD Fusion RF là <b>{new_ap}</b> so với <b>{fmt(old["average_precision_mean"])}</b> của Fusion DirectedWalk. Chênh lệch <b>{signed(delta)}</b> AP. Bản SVD bỏ text gần ngang về AP, đồng thời có AUC và F1 nhỉnh hơn bản SVD đầy đủ trên bộ này.')
deltas=[]
for seed in (42,43,44):
    a=one(svd_seed,seed=seed,profile='joint_matched',method='SVD_Fusion_RF')
    b=one(svd_seed,seed=seed,profile='joint_matched',method='Fusion_RF')
    deltas.append(signed(float(a['average_precision'])-float(b['average_precision'])))
add(f'<b>Kết quả CK4.</b> Trên âm ghép, thay RF bằng XGBoost với cùng đặc trưng SVD làm AP thay đổi {signed(hard_ap("SVD_Fusion_XGB")-float(new["average_precision_mean"]))}. Với RF, thay SVD bằng GAE làm AP thay đổi {signed(hard_ap("GAE_Fusion_RF")-float(new["average_precision_mean"]))}. Các mức chênh được tính từ số liệu trước làm tròn.', 'small')
 
# Page 6
page('PHÂN TÍCH','5. Mẫu âm, text và tính có hướng','analysis')
h2('5.1. Vì sao điểm giảm khi dùng mẫu âm ghép?')
add('Khi giữ nguyên Fusion và thay riêng âm lấy từ cặp chưa nối, AP giảm từ 0,7114 xuống 0,6155. Ở seed 42, 57,60% dương có đường hai bước, so với 1,05% ở âm ngẫu nhiên và 56,76% ở âm ghép. Cosine trung bình tương ứng 0,5430 / 0,1707 / 0,5346. Hai loại tín hiệu trở nên giống nhau hơn sau khi ghép âm.')
h2('5.2. Văn bản đóng góp bao nhiêu?')
table(['Phép so sánh','AP có text','AP bỏ text','Chênh'],[
    ('Fusion DirectedWalk, test khó','0,6155','0,6152','+0,0003'),
    ('Fusion SVD, test khó',new_ap,fmt(no_text['average_precision_mean']),signed(delta_text)),
    ('Không có đường hai bước, cân bằng 1:1','0,617029','0,613673','+0,003356'),
    ('Cấu trúc và text cùng yếu, cân bằng 1:1','0,650186','0,651182','−0,000997'),
],[W-235,77,77,81])
add('Tác động của việc thêm text đổi dấu giữa các seed ở cả hai họ Fusion. Cặp thiếu đường đi hai bước nhận được lợi ích nhỏ trong mẫu cân bằng. Nhóm cả hai tín hiệu yếu có AP giảm nhẹ. Tập phân nhóm cân bằng khác test chính có thêm âm đảo chiều.')
add('Nhóm cùng yếu gồm các cặp không có đường hai bước và có cosine thấp theo ngưỡng xác định từ train. Chênh lệch AP được tính trước khi làm tròn.', 'small')
h2('5.3. Kiểm tra chiều và xáo nhãn')
add('Log của ba seed ghi 0 chiều ngược bị lộ trong context đối với dương test. Reverse Edge Control đạt AUC 0,5000 và AP 0,4445. Xáo nhãn train 5 lần mỗi seed cho AUC 0,5008 và AP 0,4471. Kết quả này phù hợp khi phương án đối chứng thiếu tín hiệu đúng.')
add('Trên dyad một chiều, nhóm tính 1 điểm nếu hướng thật có điểm cao hơn hướng đảo, 0,5 khi bằng nhau, 0 nếu thấp hơn. Trung bình của GraphSAGE là 0,7622 và Fusion RF là 0,6698 ở cả hai bộ test. Trên toàn bộ test âm ghép, GraphSAGE đạt F1 0,6331 và AP 0,5696.')
h2('5.4. Đọc lỗi dự đoán')
add('Trong seed 42, một cặp âm có 17 đường hai bước và cosine 0,9030, nhận điểm 0,7085, vượt ngưỡng 0,3641. Một cạnh dương có 0 đường hai bước và cosine −0,0392, nhận điểm 0,2463 và bị bỏ sót. Những ví dụ này minh họa việc tín hiệu mạnh cũng xuất hiện ở mẫu âm.')
add('Bảng nguồn gồm difficulty_all_seeds.csv, orientation_summary.csv, label_shuffle_all_seeds.csv, positive_audit_results và error_examples_selected.csv.', 'small')

# Page 7
page("XẾP HẠNG THEO TÀI KHOẢN", "6. Xếp hạng với mẫu âm ngẫu nhiên", "ranking")
add("Mỗi truy vấn giữ tất cả đích dương test của một nguồn. Nhóm thêm 10 hoặc 100 đích âm cho mỗi đích dương khi đủ ứng viên. Sau khi giữ chiều đảo hợp lệ, nhóm lấy ngẫu nhiên từ các cặp chưa nối. Các cặp train và validation bị loại ở cả hai chiều. Hai tỷ lệ dùng chung thứ tự phá hòa và danh sách nhỏ nằm trong danh sách lớn.")
choices = [("Structural_LR", "Structural LR"), ("Text_SBERT", "Cosine SBERT"), ("Fusion_RF", "Fusion RF (DirectedWalk)"),
           ("Directed_GraphSAGE", "GraphSAGE"), ("DirectedSVD_Dot", "SVD trực tiếp"),
           ("SVD_Fusion_RF", "SVD Fusion RF"), ("DirectedGAE_Dot", "GAE trực tiếp"),
           ("GAE_Fusion_RF", "GAE Fusion RF"), ("SVD_Fusion_XGB", "SVD Fusion XGB"),
           ("GAE_Fusion_XGB", "GAE Fusion XGB")]
metrics = ["mrr","precision_at_10","recall_at_10","ndcg_at_10","precision_at_20","recall_at_20","ndcg_at_20"]
for ratio in (10,100):
    mean_count = ranking_value('SVD_Fusion_RF',ratio,'n_candidates')
    h2(f"6.{1 if ratio==10 else 2}. Tỷ lệ 1:{ratio} · trung bình {num(round(mean_count))} cặp mỗi seed")
    data = []
    for key, label in choices:
        row = [label]
        for metric in metrics:
            val = ranking_value(key,ratio,metric)
            best = max(ranking_value(m,ratio,metric) for m,_ in choices)
            row.append(f"<b>{fmt(val)}</b>" if val == best else fmt(val))
        data.append(row)
    table(["Phương án", "MRR", "P@10", "R@10", "nDCG@10", "P@20", "R@20", "nDCG@20"],
          data, [118,51,51,51,66,51,51,W-439], dense=True)
add("<b>Cách đọc.</b> P là tỷ lệ gợi ý đúng trong danh sách, R là phần cạnh dương tìm lại được. MRR lấy nghịch đảo vị trí đúng đầu tiên. nDCG ưu tiên đích đúng gần đầu danh sách. Nếu danh sách ngắn hơn K, mẫu số của P là số ứng viên thực tế. Mỗi nguồn có cùng trọng số. Nhóm lấy trung bình trên ba seed, mỗi seed có khoảng 1.618 nguồn.", "small")
add("Chữ đậm đánh dấu mức cao nhất mỗi cột trong mười phương án hiển thị. XGB là XGBoost. Danh sách 1:100 chứa nhiều ứng viên cạnh tranh hơn nên tìm đúng một đích trong 10 vị trí đầu khó hơn.", "small")
page("PHÂN TÍCH KẾT QUẢ", "6. Chọn mô hình và ngưỡng (tiếp)", "sensitivity")
h2("6.3. Chọn mô hình theo mục tiêu")
add(f'Với 1:100, Structural LR tìm được trung bình <b>{fmt(10*p10("Structural_LR"),2)}</b> đích đúng trong 10 vị trí đầu, SVD Fusion RF tìm được <b>{fmt(10*p10("SVD_Fusion_RF"),2)}</b> và SVD Fusion XGBoost tìm được <b>{fmt(10*p10("SVD_Fusion_XGB"),2)}</b>. Khi tăng từ 10 lên 20 vị trí, recall của SVD Fusion RF tăng từ {pct(ranking_value("SVD_Fusion_RF",100,"recall_at_10"))} lên {pct(ranking_value("SVD_Fusion_RF",100,"recall_at_20"))}.')
add(f'<b>Mục tiêu tìm đủ cạnh.</b> Trong 20 vị trí đầu ở tỷ lệ 1:100, cosine SBERT tìm lại {pct(ranking_value("Text_SBERT",100,"recall_at_20"))} số đích đúng, so với {pct(ranking_value("Structural_LR",100,"recall_at_20"))} của Structural LR. Nếu chỉ hiển thị 10 gợi ý và ưu tiên tỷ lệ đúng, Structural LR dẫn đầu bảng này.')
add(f'<b>Ảnh hưởng của GAE.</b> Khi tăng tỷ lệ từ 1:10 lên 1:100, P@10 của GAE trực tiếp giảm từ {fmt(ranking_value("DirectedGAE_Dot",10,"precision_at_10"))} xuống {fmt(p10("DirectedGAE_Dot"))}. Ở 1:100, GAE Fusion RF đạt {fmt(p10("GAE_Fusion_RF"))} và GAE Fusion XGBoost đạt {fmt(p10("GAE_Fusion_XGB"))}. Cả hai đều thấp hơn biến thể dùng SVD với cùng loại bộ phân loại.')
add("AP phân loại gộp các cặp từ nhiều nguồn trên tập âm ghép. Ranking so sánh các đích của cùng một nguồn với các âm lấy mẫu và âm đảo chiều. Hai phép đánh giá cho mỗi nguồn trọng số khác nhau và sử dụng các tập âm khác nhau.")








h2('6.4. CK3 · Thay âm trên danh sách ngắn của cùng tài khoản')
add(f'Phép thử bổ sung giữ cạnh dương và âm đảo chiều, cân số âm từ hai pool của từng nguồn, lặp lấy mẫu 32 lượt. Có <b>{num(r_count)}</b> truy vấn seed/nguồn đủ điều kiện, khoảng 61–63% số nguồn có dương. Trung vị chỉ có 2 ứng viên, nên đọc các mức điểm trong chính phép thử này.')
data=[]
for key,label in [('Structural_LR','Structural LR'),('Structural_RF','Structural RF'),('Fusion_RF','Fusion RF'),('Directed_GraphSAGE','Directed GraphSAGE')]:
    r=one(rank,model=key,metric='average_precision')
    q=one(rank,model=key,metric='precision_at_1')
    data.append((label,fmt(r['random_mean'])+' → '+fmt(r['matched_mean']),signed(r['delta_mean']),
                 fmt(q['random_mean'])+' → '+fmt(q['matched_mean'])))
table(['Phương án','AP theo nguồn','Chênh AP','Precision@1'],data,[145,132,80,W-357])
add('Âm ghép làm giảm AP theo nguồn của Fusion và Structural LR. Structural RF nhích lên, nên mức ảnh hưởng khác nhau giữa mô hình. Kết quả là kiểm tra độ nhạy có điều kiện trên các cặp đã chấm. Khoảng bootstrap trong gói chỉ dùng mô tả theo từng seed.', 'small')
h2('6.5. Chọn ngưỡng cho Fusion')
add('Cùng điểm test âm ghép, F1-max tìm lại 94,88% dương và báo nhầm 86,81% âm. BA-max đạt 47,84% recall và 29,35% FPR. Ngưỡng FPR≤10% trên validation đạt 24,50% recall và 9,26% FPR trung bình trên test. Với SVD Fusion, ngưỡng F1 trên validation cho FPR test khó '+pct(new['fpr_mean'])+'. Mô hình có AP tốt hơn vẫn cần chọn cách đổi điểm thành nhãn phù hợp với mục tiêu sử dụng.')

# Page 8
page("KIỂM CHỨNG  /  CK5", "6.6. Vì sao Structural LR xếp hạng tốt?", "diagnostic")
add("Một đường đi hai bước u → w → v cho biết u theo dõi một tài khoản đang theo dõi v. Trong danh sách ngẫu nhiên 1:100, dấu hiệu này xuất hiện ở <b>"+pct(avg_rate(100,"positive_path_rate"))+"</b> số cạnh dương và <b>"+pct(avg_rate(100,"random_path_rate"))+"</b> số mẫu âm. Tỷ lệ ở mẫu âm của bài phân loại ghép là "+pct(statistics.mean(float(r["twohop_rate"]) for r in class_checks if r["profile"]=="joint_matched"))+". Đây là một lý do khiến mô hình cấu trúc phân biệt đích dễ hơn ở phép xếp hạng ngẫu nhiên.")
h2("Huấn luyện lại LR với ít đặc trưng hơn")
add("Nhóm chuẩn hóa từng tập đặc trưng từ dữ liệu train và chọn C theo AP validation. Với cùng một nguồn, bậc ra giữ nguyên trên mọi ứng viên. Sự khác biệt về điểm đến từ đặc trưng của đích và quan hệ giữa hai tài khoản.", "small")
variants=[("LR_degree","Bậc vào, bậc ra và tích hai bậc",3),("LR_path","TwoHop, Jaccard, Adamic-Adar, RA",4),
          ("LR_AA_in","Adamic-Adar và bậc vào của đích",2),(lr_key,"Structural LR đầy đủ",7)]
table(["Đầu vào LR · tỷ lệ 1:100","Số biến","P@10 gốc","MRR gốc","P@10 khó","MRR khó"],
      [(label,count,fmt(paired(key,100,"precision_at_10","random")),fmt(paired(key,100,"mrr","random")),
        fmt(paired(key)),fmt(paired(key,100,"mrr"))) for key,label,count in variants],
      [198,44,67,63,67,W-439])
add(f'Adamic-Adar ưu tiên đường đi qua tài khoản trung gian có ít liên kết. Kết hợp chỉ số này với bậc vào của đích đã đạt {pct(paired("LR_AA_in",100,"precision_at_10","random")/p10(lr_key))} mức P@10 của LR đầy đủ trên danh sách gốc. Kết quả cho thấy hai biến này giữ được phần lớn hiệu quả xếp hạng trong mẫu đã xét.')
add(f'Với cùng 7 biến, Structural RF chỉ đạt P@10 {fmt(p10("Structural_RF"))} trên danh sách gốc, so với {fmt(p10(lr_key))} của LR. Vì vậy, chênh lệch với Fusion còn phụ thuộc cách bộ phân loại kết hợp tín hiệu.',"small")
h2("Đối chiếu từng nguồn trên danh sách ngẫu nhiên 1:100")
add("Mỗi lượt là một nguồn trong một seed. Trong 4.854 lượt, LR thắng nếu có nhiều đích đúng hơn đối thủ ở top 10. Ba cột cuối là số đích đúng trung bình của mô hình ở mỗi dòng, chia nhóm theo số cạnh dương test.", "small")
def lr_wins(model):
    row = one(win_rows,mode="random",other=model)
    return [num(row[k]) for k in ("lr_wins","ties","lr_losses")]
table(["Mô hình","LR thắng","Hòa","LR thua","1 đích","2–4 đích","≥5 đích"],
      [("Structural LR", "–","–","–",*[group_hits(lr_key,n) for n in (1,2,5)])]+
      [(label,*lr_wins(key),*[group_hits(key,n) for n in (1,2,5)]) for key,label in choices if key in
       ("Text_SBERT","Fusion_RF","SVD_Fusion_RF","SVD_Fusion_XGB","DirectedGAE_Dot","GAE_Fusion_RF","GAE_Fusion_XGB")],
      [122,63,55,63,62,70,W-435],dense=True)
add("Trong 3.027 lượt có một đích đúng, SBERT đưa đích đó vào top 10 thường xuyên hơn LR. Trong 1.166 lượt có 2–4 đích và 661 lượt có ít nhất 5 đích, LR tìm lại nhiều đích hơn. Khi ghép âm, số lượt LR thắng SVD Fusion RF giảm từ 1.685 xuống 1.097, hòa 2.947 và thua 810.", "small")
boxes("Hai ví dụ trái chiều ở seed 42", "Nguồn 56 có 101 ứng viên, tất cả đều thiếu đường hai bước. Đích đúng 2442 có bậc vào cao nhất (120). LR xếp đích này thứ nhất, SVD Fusion RF xếp thứ 94. Với nguồn 150, đích đúng 3734 có bậc vào 1. LR xếp thứ 51, còn SVD Fusion RF và SVD Fusion XGBoost cùng xếp thứ nhất.")
page("THIẾT KẾ VÀ ĐỐI CHIẾU  /  CK5", "6.7. Khi các đích âm giống đích đúng", "hard_design")
add("Nhóm giữ nguyên mô hình, nguồn, đích dương, âm đảo chiều và số ứng viên của từng truy vấn. Chỉ các đích âm thuộc cặp chưa nối được chọn lại. Với từng nguồn, nhóm lần lượt ghép mỗi đích đúng với đích âm gần nhất còn lại và lặp đến khi đủ số lượng.")
h2("Cách chọn âm khó")
add("Ứng viên phải khác nguồn, vắng cả hai chiều trong đồ thị quan sát và nằm ngoài các cặp train, validation và mẫu âm huấn luyện GAE. Nhóm ưu tiên cùng trạng thái có hoặc thiếu đường hai bước. Trong nhóm đó, đích gần nhất có khoảng cách D² nhỏ nhất.")
boxes("Khoảng cách giữa một đích âm và một đích đúng",
      "D² = [Δ ln(1 + d)]² + [Δ ln(1 + h)]² + (Δ c / 0,15)²<br/>d là bậc vào của đích, h là số đường hai bước từ nguồn và c là cosine SBERT với nguồn. Δ là hiệu giữa hai đích. Cấu trúc lấy từ context. Mỗi đích chỉ được chọn một lần cho mỗi nguồn.")
add("Khi hết đích cùng trạng thái, nhóm lấy đích gần nhất còn đủ điều kiện. Danh sách 1:10 vẫn là tập con của 1:100. Cả hai dùng cùng thứ tự phá hòa với lần chạy gốc. Nhãn đích đúng phục vụ thiết kế phép thử, không tham gia tính điểm của mô hình.", "small")
h2("Độ khó thay đổi bao nhiêu?")
table(["Tỷ lệ","Loại cặp","Có đường hai bước","Cosine trung bình"],
      [(f"1:{ratio}",label,pct(avg_rate(ratio,key+"_path_rate")),fmt(avg_rate(ratio,key+"_mean_cosine")))
       for ratio in (10,100) for key,label in (("positive","Dương"),("random","Âm ngẫu nhiên + đảo chiều"),("hard","Âm ghép + đảo chiều"))],
      [68,185,132,W-385])
add("Bảng lấy trung bình ba seed. Trong mỗi seed, mỗi cặp đóng góp một lần. Tỷ lệ nới và tỷ lệ trùng đích bên dưới gộp số lượt của ba seed, sau khi tách âm đảo chiều bắt buộc.", "small")
table(["Tỷ lệ","Số lượt ghép","Phải nới điều kiện","Tỷ lệ nới","Trùng đích âm gốc"],
      [(f"1:{ratio}",num(stat_sum(ratio,"sampled")),num(stat_sum(ratio,"relaxed")),
        pct(stat_sum(ratio,"relaxed")/stat_sum(ratio,"sampled")),pct(stat_sum(ratio,"reused")/stat_sum(ratio,"sampled")))
       for ratio in (10,100)], [60,99,118,80,W-357])
add("Ở tỷ lệ 1:100, nguồn có nhiều cạnh dương có thể dùng gần hết các đích hợp lệ. Khi đó tập âm ghép và tập ngẫu nhiên có phần giao lớn hơn. Vì vậy, 1:100 có nhiều đối thủ hơn nhưng mức độ tương đồng với đích đúng có thể thấp hơn 1:10.")
add("Đây là phép kiểm tra độ nhạy trên một snapshot. Trong sử dụng thực tế, hệ thống chưa biết đích đúng để chọn âm theo cách này.", "small")
page("KẾT QUẢ  /  CK5", "6.8. So sánh xếp hạng với âm khó", "hard_results")
add("Mỗi bảng so sánh cùng nguồn và số ứng viên trên ba seed. P@10 gốc dùng mẫu âm ngẫu nhiên kèm âm đảo chiều. Δ là P@10 khó trừ P@10 gốc, tính trước khi làm tròn. Các chỉ số còn lại thuộc danh sách âm khó. Chữ đậm đánh dấu giá trị cao nhất trong từng cột điểm của 10 mô hình chính.", "small")
for ratio in (10,100):
    h2(f"Tỷ lệ 1:{ratio}")
    grid = []
    for key, label in choices:
        entry = [label]
        for metric, mode in [("precision_at_10","random"), ("precision_at_10","matched"),
                             ("precision_at_10","delta"), ("mrr","matched"), ("ndcg_at_10","matched"),
                             ("precision_at_20","matched"), ("recall_at_20","matched")]:
            val = paired(key,ratio,metric,mode)
            best = max(paired(n,ratio,metric,mode) for n,_ in choices)
            if mode == "delta":
                cell = signed(val)
            else:
                cell = f"<b>{fmt(val)}</b>" if val==best else fmt(val)
            entry.append(cell)
        grid.append(entry)
    table(["Phương án","P@10 gốc","P@10 khó","Δ P@10","MRR","nDCG@10","P@20","R@20"],grid,
          [109,62,63,58,49,65,49,W-455],dense=True)
gap_before = p10(lr_key)-p10(rf_key)
gap_after = lr_p-rf_p
add(f'<b>Ở tỷ lệ 1:100,</b> khoảng cách P@10 giữa Structural LR và SVD Fusion RF thu hẹp từ {fmt(gap_before)} xuống {fmt(gap_after)}. Với 10 gợi ý, LR tìm lại trung bình {fmt(10*lr_p,2)} đích đúng và SVD Fusion RF tìm lại {fmt(10*rf_p,2)} đích đúng.')
add(f'<b>Ở 1:10,</b> SVD Fusion RF đứng đầu về MRR ({fmt(paired(rf_key,10,"mrr"))}) và nDCG@10 ({fmt(paired(rf_key,10,"ndcg_at_10"))}). LR chỉ dùng Adamic-Adar và bậc vào đạt P@10 {fmt(paired("LR_AA_in",10))}, nhỉnh hơn LR đầy đủ. Ba seed cùng một đồ thị chưa đủ để khẳng định khác biệt nhỏ này ổn định.', "small")

add(f'Ở 1:100, SVD Fusion RF tìm lại {pct(paired(rf_key,100,"recall_at_20"))} đích đúng trong top 20, cao hơn LR ({pct(paired(lr_key,100,"recall_at_20"))}). GraphSAGE tăng nhẹ P@10 ở cả hai tỷ lệ. Mẫu ghép làm các đích giống nhau hơn về đặc trưng đã chọn, nhưng tác động lên từng mô hình khác nhau.', "small")
page("PHÂN TÍCH THEO NGUỒN  /  CK5", "6.9. Khi nào Fusion vượt Structural LR?", "conditions")
add("Ở tỷ lệ 1:100, Structural LR có P@10 cao hơn khi tính trên toàn bộ truy vấn. Để xem kết quả này có đúng với từng nhóm hay không, nhóm tách các nguồn theo khả năng tìm đủ đích âm có cùng trạng thái đường hai bước với đích dương.")
detail = rows(hard_dir/"matching_groups.csv")
def subgroup(ratio, group, band, model):
    found = [r for r in detail if r["profile"] == f"ratio{ratio}" and r["matching_group"] == group and r["positives"] == band and r["model"] == model]
    assert sorted(int(r["seed"]) for r in found)==[42,43,44]
    return sum(int(r["queries"]) for r in found),statistics.mean(float(r["precision_at_10"]) for r in found)
def contrast(ratio,group,band,label):
    n,a=subgroup(ratio,group,band,lr_key)
    nn,b=subgroup(ratio,group,band,rf_key)
    assert n==nn
    bold=lambda x,y: '<b>'+fmt(x)+'</b>' if x>y else fmt(x)
    return (label,num(n),bold(a,b),bold(b,a),signed(b-a))
story.append(chart())
h2("So sánh trên cùng các danh sách ứng viên")
table(["Điều kiện ghép âm","Lượt","P@10 LR","P@10 SVD RF","Δ Fusion − LR"],[
    contrast(ratio,g,"all",f"1:{ratio} · {label}") for ratio in (10,100)
    for g,label in (("strict","Ghép đủ"),("relaxed","Có nới"),("all","Toàn bộ"))
],[152,65,83,101,W-401])
add("Một lượt là một tài khoản nguồn trong một seed. Ghép đủ nghĩa là mọi lần ghép đều giữ trạng thái có hoặc thiếu đường hai bước. Có nới nghĩa là ít nhất một lần phải bỏ điều kiện này. Cột SVD RF chỉ SVD Fusion RF. Điểm là trung bình ba seed, mỗi seed lấy trung bình theo nguồn. Số lượt là tổng ba seed.", "small")
add("Ở 1:100, SVD Fusion RF dẫn trong nhóm ghép đủ ở cả ba seed. Nhóm phải nới điều kiện tập trung nhiều nguồn có nhiều đích đúng. Trong 661 lượt có từ năm đích đúng, 613 lượt phải nới. Nguồn có nhiều đích đúng cũng có thể đạt P@10 cao hơn.")
h2("Giữ cố định một đích đúng ở tỷ lệ 1:100")
table(["Điều kiện ghép âm","Lượt","P@10 LR","P@10 SVD RF","Δ Fusion − LR"],[
    contrast(100,g,"1",label) for g,label in (("strict","Ghép đủ"),("relaxed","Có nới"))
],[152,65,83,101,W-401])
add("Khi chỉ có một đích đúng, P@10 tối đa là 0,1. Nhân P@10 với 10 cho tỷ lệ tìm thấy đích đó. Ở nhóm ghép đủ, SVD Fusion RF đưa đích đúng vào top 10 trong "+pct(10*subgroup(100,"strict","1",rf_key)[1])+" số lượt theo trung bình ba seed, còn LR đạt "+pct(10*subgroup(100,"strict","1",lr_key)[1])+". Khi phải nới, thứ tự hai mô hình đảo lại.")
boxes("Diễn giải", "Kết quả phụ thuộc vào đặc điểm của nguồn và cách tạo danh sách ứng viên. Phân nhóm này được thực hiện sau thí nghiệm. Ngay cả khi số đích đúng bằng nhau, bậc của nguồn và số ứng viên hợp lệ vẫn có thể khác nhau. Vì vậy, chưa thể quy chênh lệch cho riêng việc nới điều kiện.")
page('BÀN GIAO VÀ TÁI LẬP','7. Prototype, cấu trúc và giới hạn','reproduce')
h2('7.1. Trình diễn')
add('Chạy công cụ ngoại tuyến để chọn một tài khoản nguồn từ tập test đã lưu. Công cụ sắp xếp ứng viên bằng điểm đã tính và in nhãn, Precision@K, Recall@K của hai mô hình. Mặc định demo so SVD Fusion RF và Structural LR ở seed 42. Có thể chọn hai trong 24 phương án. Danh sách này lấy từ test phân loại, tách biệt với ranking 1:100.')
boxes("Chạy từ thư mục gốc", "Kiểm tra và demo &nbsp; <b>python main.py</b><br/>Kiểm thử &nbsp; <b>python main.py test</b><br/>CK1–CK3 &nbsp; <b>python main.py benchmark --out ../run_bench</b><br/>CK4 &nbsp; <b>python main.py top-k --out ../run_top_k</b><br/>CK5 &nbsp; <b>python main.py prepare --work ../enc</b><br/>&nbsp; &nbsp; &nbsp; &nbsp; <b>python main.py hard-ranking --work ../enc --out ../run_hard</b>")
h2('7.2. Đọc code và kiểm tra lại đúng kết quả')
table(['Thành phần','Chức năng hoặc bằng chứng'],[
    ('pipeline/run_training.py','Chạy tám bước huấn luyện và đánh giá. Cần cài requirements.txt, gồm PyTorch.'),
    ('pipeline/run_benchmarks.py','So khớp hash 7 đầu vào rồi chạy kiểm toán thời gian, Directed SVD và xếp hạng danh sách ngắn.'),
    ('results_reference/ và logs/','Điểm, nhãn, bảng và 8 log của lần chạy tham chiếu 22/11/2026. Kết quả này làm mốc so sánh.'),
    ('results_final/','Kết quả mới, các file cấu hình và nhật ký chạy lại từ chính thư mục bàn giao.'),
    ('tools/demo_offline.py','So điểm và chỉ số top K trên danh sách ứng viên test đã có điểm.'),
    ("models/run_xgb_gae.py","Huấn luyện CK4 và gọi ranking_xgb_gae.py để chấm cùng các ứng viên theo nguồn."),
    ('README.md','Cài thư viện, chạy lại, đọc kết quả và các giới hạn của bài.'),
],[199,W-199])
add("Điểm xếp hạng gốc của 10 mô hình chính đã được tái lập trên cả ba seed. So sánh CK5 dùng cùng bộ chấm cho hai danh sách của từng nguồn. Các phép kiểm tra xác nhận số ứng viên, đích đúng, chiều đảo và việc loại dyad train, validation, âm tái tạo GAE.", "small")
add("Khi chạy lại, nhóm cố định hai luồng BLAS cho SVD ở CK2, CK4 và CK5. Các bảng tổng hợp của CK2–CK4 khớp lần chạy tham chiếu. Nhóm tính lại chỉ số CK5 từ kết quả từng truy vấn. Xem logs/run_check/comparison.csv và logs/run_check/quick.log.", "small")
h2('7.3. Giới hạn và hướng tiếp theo')
add('Snapshot có giới hạn về thời điểm tạo cạnh. Cohort gồm các tài khoản có text và các phép ghép âm dùng nhãn quan sát để dựng benchmark. Danh sách 1:10/1:100 và phép danh sách ngắn đều chỉ lấy mẫu ứng viên. Các split cùng xuất phát từ một đồ thị, vì vậy cần một dataset hoặc mốc độc lập để đánh giá khả năng tổng quát.')
add('Bước tiếp theo là thu nhiều snapshot theo lịch, dùng ID ổn định của tài khoản, ghi lại chiều cạnh và thời điểm quan sát. Dùng mốc chốt thời gian để tạo đặc trưng và đánh giá các cạnh chỉ xuất hiện sau mốc đó.')

# Page 9
page('TÀI LIỆU THAM KHẢO','Tài liệu tham khảo','references')
for line_text in [
    '[1] A. Grover và J. Leskovec. <i>node2vec: Scalable Feature Learning for Networks.</i> KDD, 2016. <link href="https://arxiv.org/abs/1607.00653" color="#164775">arXiv:1607.00653</link>.',
    '[2] N. Reimers và I. Gurevych. <i>Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.</i> EMNLP-IJCNLP, 2019. <link href="https://aclanthology.org/D19-1410/" color="#164775">ACL Anthology D19-1410</link>.',
    '[3] W. Hamilton, Z. Ying và J. Leskovec. <i>Inductive Representation Learning on Large Graphs.</i> NeurIPS, 2017. <link href="https://snap.stanford.edu/graphsage/" color="#164775">Trang GraphSAGE</link>.',
    '[4] scikit-learn 1.7.2. <i>RandomForestClassifier.</i> <link href="https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html" color="#164775">Tài liệu API</link>.',
    '[5] scikit-learn 1.7.2. <i>average_precision_score.</i> <link href="https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html" color="#164775">Tài liệu API</link>.',
    '[6] fjcob1. <i>BlueSkyRelationships.</i> <link href="https://www.kaggle.com/datasets/fjcob1/blueskyrelationships" color="#164775">Bộ dữ liệu Kaggle</link>.',
    '[7] Nhóm 05. Báo cáo giữa kỳ 1 và giữa kỳ 2 Rev2. Các log gốc và điểm dự đoán của lần chạy tham chiếu nằm trong thư mục results_reference/ và logs/.',
    '[8] N. Halko, P. G. Martinsson và J. A. Tropp (2009). <i>Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions.</i> <link href="https://arxiv.org/abs/0909.4061" color="#164775">arXiv:0909.4061</link>.',
    '[9] T. N. Kipf và M. Welling (2016). <i>Variational Graph Auto-Encoders.</i> <link href="https://arxiv.org/abs/1611.07308" color="#164775">arXiv:1611.07308</link>. Nguồn tham khảo cho ý tưởng tái tạo cạnh. Nhóm dùng GAE tất định với hai vai trò nguồn và đích.',
    '[10] T. Chen và C. Guestrin (2016). <i>XGBoost: A Scalable Tree Boosting System.</i> <link href="https://arxiv.org/abs/1603.02754" color="#164775">arXiv:1603.02754</link>.',
]: add(line_text)

page("PHỤ LỤC  /  KIỂM TRA KẾT QUẢ","Phụ lục. Từ dữ liệu đến kết luận","appendix")
h2("A. Quy trình thí nghiệm")
table(["Bước","Dữ liệu và thao tác","Điều cần kiểm tra"],[
 ("1 · Dựng mạng","Ghép danh sách theo dõi với 4.506 tài khoản có văn bản, giữ hướng u → v.","Cùng thứ tự ID giữa đồ thị và vector SBERT."),
 ("2 · Chia dyad","Tách context, train, validation, test bằng seed 42, 43 và 44.","Không có hướng đảo của cạnh test trong context."),
 ("3 · Huấn luyện","Tạo đặc trưng từ context, học trên train, chọn cấu hình và ngưỡng trên validation.","Cố định mô hình trước khi so sánh các bộ test."),
 ("4 · Đánh giá","Phân loại từng cặp và xếp hạng theo từng nguồn. Thay cách lấy âm có kiểm soát.","Phân biệt AP toàn tập với P@10 của từng nguồn.")
],[89,229,W-318],dense=True)
h2("B. Truy vết các kết quả chính")

table(['Nội dung','File dùng để kiểm tra lại'],[
    ('16 phương án tham chiếu','results_reference/results/metrics_summary.csv'),
    ('Bốn phương án SVD và các baseline đối chiếu','results_final/svd/classification_summary.csv và per_seed_metrics.csv'),
    ('Tham số và điểm Directed SVD','results_final/svd/tuning.csv và sáu bảng seed/profile có nhãn'),
    ('Các mẫu được dùng trong CK3','results_final/paired_ranking/query_coverage.csv và protocol.json'),
    ('Kết quả và độ bao phủ CK3','results_final/paired_ranking/aggregate.csv và coverage_summary.csv'),
    ('Kiểm toán dữ liệu thời gian','results_final/temporal_scope.json'),
    ('Trạng thái chạy thí nghiệm','results_final/run_status.json và results_final/logs/'),
    ("Phân loại và xếp hạng CK4","results_final/top_k/classification_summary.csv và ranking_summary.csv"),
    ("Từng seed, từng truy vấn CK4","results_final/top_k/ranking_per_seed.csv và seed*_query_metrics.csv"),
    ("Âm khó và biến thể LR (CK5)","results_final/hard_ranking/comparison.csv và difficulty.csv"),
    ("Theo nguồn và nhóm (CK5)","Trong hard_ranking/ có lr_comparison.csv, hits_by_group.csv, examples.csv và các bảng seed*_metrics.csv."),
    ("Phân nhóm theo điều kiện và số đích","results_final/hard_ranking/matching_groups.csv"),
],[174,W-174],dense=True)
boxes("Kết luận theo ba câu hỏi nghiên cứu", "RQ1 · SVD Fusion RF dẫn về AP trên bộ âm ghép, GraphSAGE đạt F1 cao hơn ở ngưỡng đã chọn. RQ2 · Lợi ích trung bình của văn bản nhỏ và thay đổi theo nhóm. RQ3 · LR dẫn P@10 trên toàn bộ danh sách âm khó 1:100, nhưng SVD Fusion RF dẫn trong nhóm ghép đủ. Kết luận chỉ áp dụng cho mẫu đã quan sát.")
class Doc(BaseDocTemplate):
    def afterFlowable(self, f):
        if hasattr(f,'key'):
            self.canv.bookmarkPage(f.key)
            self.canv.addOutlineEntry(f.label,f.key,0,False)

def furniture(canvas,doc):
    canvas.saveState()
    canvas.setFillColor(blue)
    canvas.rect(margin,height-39,17,2.7,fill=1,stroke=0)
    canvas.setFont('Strong',8.4)
    canvas.setFillColor(navy)
    canvas.drawString(margin+24,height-40,'IS353  /  G05 A.2')
    canvas.setFont('Text',8.4)
    canvas.setFillColor(muted)
    canvas.drawRightString(width-margin,height-40,'BÁO CÁO CUỐI KỲ')
    canvas.setStrokeColor(line)
    canvas.line(margin,34,width-margin,34)
    canvas.drawString(margin,20,'Khôi phục liên kết trong mạng Bluesky có hướng')
    canvas.setFont('Strong',8.4)
    canvas.drawRightString(width-margin,20,f'{doc.page:02d}')
    canvas.restoreState()

doc=Doc(str(output),pagesize=A4,title='G05 A.2 - Báo cáo cuối kỳ',author='Nhóm 05 - IS353')
frame=Frame(margin,46,W,height-101,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
doc.addPageTemplates(PageTemplate(id='standard',frames=[frame],onPage=furniture))
doc.build(story)
print(output)

