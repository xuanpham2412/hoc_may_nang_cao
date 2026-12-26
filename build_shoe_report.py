"""Create Word coursework documentation from the actual local ShoeGuard experiment."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
def setup():
 d=Document();s=d.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11)
 s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
 for st in d.styles:
  if st.type in [1,2]:
   st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
   rf=st.element.get_or_add_rPr().get_or_add_rFonts()
   for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
    if qn('w:'+key) in rf.attrib:del rf.attrib[qn('w:'+key)]
   rf.set(qn('w:eastAsia'),'Times New Roman')
  for border in st.element.xpath('./w:pPr/w:pBdr'):border.getparent().remove(border)
 n=d.styles['Normal'];n.font.size=Pt(12);n.paragraph_format.line_spacing=1.1;n.paragraph_format.space_after=Pt(6)
 for k,size in [('Title',18),('Heading 1',15),('Heading 2',13)]:d.styles[k].font.size=Pt(size)
 f=s.footer.paragraphs[0];f.alignment=1;f.add_run('ShoeGuard – Học máy nâng cao   ')
 fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)
 return d
def p(d,t):return d.add_paragraph(t)
def h(d,t,l=1):return d.add_heading(t,l)
def page(d,t):
 if t.startswith(('1. Bài toán','8. Tái lập','9. Kết luận')):
  d.add_page_break()
 h(d,t)
def table(d,heads,rows):
 t=d.add_table(rows=1,cols=len(heads));t.autofit=False
 for c,txt in zip(t.rows[0].cells,heads):c.text=str(txt)
 for vals in rows:
  for c,txt in zip(t.add_row().cells,vals):c.text=str(txt)
 for i,row in enumerate(t.rows):
  props=row._tr.get_or_add_trPr()
  props.append(OxmlElement('w:cantSplit'))
  if i==0:props.append(OxmlElement('w:tblHeader'))
  for cell in row.cells:
   for para in cell.paragraphs:
    para.paragraph_format.space_after=Pt(4)
    para.paragraph_format.keep_with_next=i==0
    for run in para.runs:run.font.size=Pt(10);run.bold=i==0
   pr=cell._tc.get_or_add_tcPr();bd=OxmlElement('w:tcBorders')
   for side in ['top','left','bottom','right']:
    e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');bd.append(e)
   pr.append(bd)
   if i==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E7E6E6');pr.append(sh)
 return t
def link(d,label,url):
 para=d.add_paragraph();rel=para.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
 hl=OxmlElement('w:hyperlink');hl.set(qn('r:id'),rel);run=OxmlElement('w:r');txt=OxmlElement('w:t');txt.text=label;run.append(txt);hl.append(run);para._p.append(hl)
 return para
def pic(d,path,caption,width=6):
 if path.exists():
  d.add_picture(str(path),width=Inches(width))
  picture=d.paragraphs[-1]
  picture.alignment=WD_ALIGN_PARAGRAPH.CENTER
  picture.paragraph_format.keep_with_next=True
  label=d.add_paragraph(caption,style='Caption')
  label.alignment=WD_ALIGN_PARAGRAPH.CENTER
def flat(v,prefix=''):
 if isinstance(v,dict):
  for k,x in v.items():yield from flat(x,prefix+'.'+k if prefix else k)
 elif isinstance(v,list):
  if len(str(v))<170:yield prefix,str(v)
 else:yield prefix,str(v)

def report(m):
 d=setup();p(d,'BÁO CÁO BÀI TẬP CUỐI MÔN').alignment=1
 d.add_heading('Ứng dụng các thuật toán Học máy nâng cao trong dự đoán rủi ro hoàn trả đơn hàng kinh doanh giày trực tuyến',0)
 p(d,'Hệ thống minh họa ShoeGuard\nMôn học: Học máy nâng cao\nLớp: D18CNPM5\nSinh viên / nhóm: ........................................\nMã sinh viên: ........................................\nGiảng viên: ........................................\nBản thực nghiệm: 10/12/2026')
 h(d,'Tóm tắt',2)
 p(d,'Đề tài xây dựng hệ thống hỗ trợ đánh giá rủi ro hoàn đơn trong kinh doanh giày trực tuyến. Hệ thống dùng các thông tin có trước khi xử lý đơn như loại giày, hình thức thanh toán, lịch sử hoàn, số đơn đã mua, giá trị đơn, khoảng cách giao và giảm giá để ước lượng điểm số hoàn đơn. Mô hình được đóng gói trong pipeline tiền xử lý và triển khai bằng Streamlit để dự đoán từng đơn, phân tích CSV và minh họa kịch bản thay đổi một yếu tố.')
 p(d,'Toàn bộ dữ liệu huấn luyện trong phiên bản này là dữ liệu mô phỏng được sinh bằng mã Python. Do đó, số liệu đánh giá chỉ đo khả năng học các giả định trong bộ sinh, không chứng minh hiệu quả trên cửa hàng thật. Báo cáo phân biệt công thức sinh nhãn, mô hình học, ngưỡng phân loại và các mức rủi ro dùng để minh họa nghiệp vụ. Số liệu thực nghiệm lấy từ models/model_metrics.json của dự án đi kèm.')
 page(d,'1. Bài toán, phạm vi và mục tiêu')
 p(d,'Một đơn hàng có thể được hoàn vì không vừa size, khác kỳ vọng, vấn đề giao nhận hoặc nhiều nguyên nhân khác. Dự án không quan sát được các nguyên nhân thực tế này: nó mô phỏng một tác vụ phân loại nhị phân, với returned = 1 là có hoàn và returned = 0 là không hoàn. Mục tiêu là trình diễn một quy trình học máy có thể tái lập và hiểu rõ giới hạn của mô hình.')
 p(d,'Các nghiên cứu về bán lẻ thời trang trực tuyến đã khảo sát dự đoán hoàn trước xử lý đơn từ thuộc tính sản phẩm, thông tin đơn và lịch sử khách. ShoeGuard chọn cách tiếp cận dữ liệu bảng để minh họa quy trình với phạm vi phù hợp bài tập cuối môn.')
 link(d,'Nghiên cứu dự đoán hoàn trong bán lẻ thời trang trực tuyến (2024)','https://doi.org/10.3390/electronics13071398')
 h(d,'1.1. Phát biểu toán học',2)
 p(d,'Cho vector x mô tả đơn tại thời điểm ra quyết định, mô hình trả điểm p̂ = fθ(x). Nhãn dự đoán ŷ = 1 nếu p̂ ≥ t; ngược lại ŷ = 0. θ được học từ train; t được chọn trên validation, với mô hình cuối t = 0,27. Điểm số là ước lượng trên dữ liệu mô phỏng, không phải độ chắc chắn rằng một đơn thực tế sẽ hoàn.')
 h(d,'1.2. Mục tiêu kiểm chứng được',2)
 p(d,'Xây dựng dữ liệu và từ điển đặc trưng; kiểm tra tiền xử lý phân loại và số; so sánh Logistic Regression, MLP và Random Forest theo cùng protocol; đánh giá confusion matrix, precision, recall, F1, ROC-AUC và Average Precision; hoàn thiện giao diện với hướng dẫn và kiểm tra đầu vào; lưu mô hình, chỉ số và dấu vết để chạy lại.')
 h(d,'1.3. Liên hệ với môn học',2)
 p(d,'Đề tài vận dụng học có giám sát, phân loại nhị phân, gradient descent, hàm sigmoid và cross-entropy. MLP bổ sung tầng ẩn, ReLU và backpropagation đúng phần mạng nơ-ron trong môn học; Random Forest là mô hình đối chiếu phi tuyến. Chất lượng bài được đánh giá bằng thiết kế thực nghiệm và khả năng giải thích, không phải bằng lời khẳng định mạng nơ-ron luôn tốt nhất.')
 link(d,'Tài liệu lớp: MLP – Huấn luyện, Bài 3-2','https://drive.google.com/file/d/1XbQmINP2I8svVyXA65y9rUfLDzH9ps1O/view')
 page(d,'2. Nguồn gốc dữ liệu và bộ sinh mô phỏng')
 p(d,'Nguồn trực tiếp là hàm generate_shoe_orders trong train_model.py. Hàm dùng numpy.random.default_rng với seed 42 để sinh 3.000 đơn. File data/raw/shoe_orders.csv là đầu ra của mã sinh, không phải bản xuất từ cửa hàng, Kaggle hay nền tảng thương mại điện tử. Các phân phối và hệ số dưới đây là giả định thiết kế nhằm minh họa, không phải số liệu đã khảo sát khách hàng.')
 p(d,'Loại giày có năm nhóm Sneaker, Sandals, Boots, Loafers, Running với xác suất lần lượt 0,35; 0,20; 0,15; 0,15; 0,15. Phương thức thanh toán có COD, BankTransfer, EWallet với tỷ lệ 0,60; 0,25; 0,15. Size chọn trong 36–43; số đơn trước chọn từ 1 đến 29; giá trị đơn chọn từ 250.000 đến dưới 3.500.000 đồng. Khoảng cách là biến mũ có scale 12 cộng 1, làm tròn một chữ số thập phân.')
 p(d,'Lịch sử hoàn là hỗn hợp hai phân phối beta: khoảng 15% mẫu thuộc nhóm lịch sử hoàn cao Beta(4,2), còn lại Beta(1,5;6). Khách mới được xác định bằng số đơn trước ≤ 2. Mức giảm giá chọn trong 0, 5, 10, 15, 20, 30%. Các giả định này tạo ra dữ liệu có miền hợp lệ, nhưng chưa mô phỏng chuỗi đơn theo thời gian hoặc sự phụ thuộc giữa nhiều đơn của cùng khách hàng.')
 h(d,'2.1. Công thức sinh nhãn',2)
 p(d,'z = −2,5 + 2,6r + 0,55·I(COD) + 0,35·I(Boots) + 0,15·I(Sneaker) + 0,012d + 0,008q + 0,25n. Trong đó r là tỷ lệ hoàn trước đây, d là khoảng cách km, q là giảm giá tính theo điểm phần trăm, n là chỉ báo khách mới. Bộ sinh tính p = sigmoid(z), giới hạn p trong [0,02;0,92], sau đó rút nhãn returned từ Bernoulli(p).')
 p(d,'Nhãn được rút ngẫu nhiên, không phải quy tắc “điểm cao luôn hoàn”. Hai đơn có cùng đặc trưng vẫn có thể nhận nhãn khác nhau. Mô hình chỉ có thể học khuynh hướng thống kê; vì vậy kết quả không đạt 100% là điều bình thường. Logistic Regression có cấu trúc gần công thức sinh nên là một baseline đặc biệt quan trọng; nếu nó tốt hơn MLP, đó là kết quả có thể giải thích được.')
 page(d,'2.2. Từ điển dữ liệu và thời điểm sử dụng')
 table(d,['Cột','Ý nghĩa / đơn vị','Yêu cầu'],[
 ('shoe_type','Loại giày, năm nhóm','Biết trước xử lý đơn'),('size','Cỡ giày 36–43 trong train','Không đồng nghĩa mức độ vừa chân'),('payment_method','COD / BankTransfer / EWallet','Mã nhóm, không phải thứ tự'),('customer_return_rate','Tỷ lệ hoàn lịch sử 0–1','Chỉ tính từ đơn đã kết thúc trước đơn mới'),('customer_past_orders','Số đơn trước đó','Không cộng đơn đang dự đoán'),('order_price','Giá trị đơn, VNĐ','Dữ liệu train dưới 3,5 triệu'),('shipping_km','Khoảng cách giao, km','Không phải thời gian giao'),('discount_pct','Giảm giá, điểm phần trăm','Ví dụ 20 nghĩa là 20%'),('is_new_customer','1 nếu số đơn trước ≤2','Phải nhất quán với số đơn trước'),('returned','Nhãn 0/1','Loại khỏi đầu vào khi dự đoán')])
 h(d,'2.3. Rò rỉ dữ liệu có thể xuất hiện ở đâu?',2)
 p(d,'Trong bộ sinh, lịch sử hoàn là một biến độc lập được giả định đã có trước đơn. Nếu thu thập dữ liệu thật, không được tính customer_return_rate bằng tất cả các đơn bao gồm đơn hiện tại hoặc các đơn tương lai. Phải xác định cửa sổ quan sát và thời gian chờ nhãn hoàn rõ ràng. Chia ngẫu nhiên theo dòng cũng có thể trộn nhiều đơn của cùng khách giữa train và test; cần chia theo thời gian hoặc khách hàng khi có dữ liệu thật.')
 p(d,'Size, giá trị đơn và số đơn trước không trực tiếp nằm trong logit sinh nhãn (trừ số đơn trước tạo biến khách mới). Một hệ số học khác 0 cho các cột này trên mẫu hữu hạn có thể do nhiễu và tương quan. Không nên dùng hệ số đó để kết luận giá giày hoặc size gây ra hoàn đơn.')
 page(d,'3. Tiền xử lý và Logistic Regression')
 p(d,'ColumnTransformer xử lý hai cột phân loại bằng OneHotEncoder và bảy cột số bằng StandardScaler. Mã hóa one-hot tạo chỉ báo cho từng nhóm thay vì gán số thứ tự tùy ý. StandardScaler biến đổi mỗi cột thành (x − μtrain)/σtrain. Toàn bộ bước tiền xử lý được đặt trong Pipeline với mô hình, giúp train và giao diện dùng cùng cách biến đổi.')
 link(d,'scikit-learn: Pipeline và chống rò rỉ dữ liệu','https://scikit-learn.org/stable/common_pitfalls.html')
 h(d,'3.1. Mô hình tuyến tính trên log-odds',2)
 p(d,'Logistic Regression tính z = wᵀx′ + b, p̂ = sigmoid(z), trong đó x′ là vector sau tiền xử lý. Mô hình tuyến tính trong không gian log-odds, không phải tuyến tính trực tiếp theo xác suất. Sigmoid là σ(z) = 1/(1+exp(−z)); đạo hàm σ′(z) = σ(z)(1−σ(z)).')
 p(d,'Hàm mục tiêu dựa trên binary cross-entropy: L = −(1/N)Σ[y ln(p̂)+(1−y) ln(1−p̂)] cộng regularization theo quy ước của thư viện. Gradient của loss theo logit là p̂−y. Hệ số regularization hạn chế độ lớn trọng số và giúp giảm quá khớp; nó không bảo đảm mô hình có giá trị kinh doanh.')
 h(d,'3.2. Giải thích đóng góp đặc trưng',2)
 p(d,'Với mô hình logistic, z = b + Σwⱼx′ⱼ. Giao diện có thể xếp hạng các giá trị wⱼx′ⱼ theo độ lớn và dấu để minh họa tăng/giảm log-odds trong mô hình. Đây không phải SHAP, không phải điểm phần trăm xác suất và không chứng minh nhân quả. Dấu của đặc trưng chuẩn hóa còn phụ thuộc mốc trung bình train. Không dùng cách tính hệ số logistic cho MLP hoặc Random Forest.')
 link(d,'scikit-learn: LogisticRegression','https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html')
 page(d,'4. MLP và mô hình đối chiếu Random Forest')
 h(d,'4.1. MLP: lan truyền thuận',2)
 p(d,'Đặt a⁽⁰⁾ = x′. Mỗi tầng ẩn tính z⁽ˡ⁾ = W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾ và a⁽ˡ⁾ = ReLU(z⁽ˡ⁾), với ReLU(z) = max(0,z). Tầng ra nhị phân dùng sigmoid để tạo điểm số. MLP có thể học tương tác phi tuyến giữa các biến, nhưng với dữ liệu nhỏ và công thức sinh gần logistic, khả năng biểu diễn lớn hơn không bảo đảm kết quả tốt hơn.')
 h(d,'4.2. Lan truyền ngược và tối ưu',2)
 p(d,'Backpropagation dùng quy tắc chuỗi để tính gradient. Với sigmoid và cross-entropy ở đầu ra, δout = p̂−y. Ở tầng ẩn, δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀδ⁽ˡ⁺¹⁾) ⊙ g′(z⁽ˡ⁾). Gradient theo W bằng sai số của tầng nhân kích hoạt tầng trước. Adam dùng các trung bình trượt của gradient và bình phương gradient để cập nhật tham số; nó là thuật toán tối ưu, khác với backpropagation là cách tính gradient.')
 p(d,'Một epoch là một lượt đi qua tập dùng cập nhật trọng số. MLP trong demo có hai tầng ẩn 32 và 16 nút, batch size 64, tốc độ học ban đầu 0,001 và regularization L2 với alpha = 0,01. MLP giữ riêng 15% tập train để dừng sớm, với tối đa 500 epoch và khoảng chờ 25 epoch. Tập validation ngoài được dùng sau huấn luyện để so sánh các mô hình.')
 h(d,'4.3. Random Forest',2)
 p(d,'Rừng ngẫu nhiên kết hợp nhiều cây được huấn luyện từ các mẫu bootstrap và tập con đặc trưng. Dự đoán tổng hợp giảm dao động so với một cây đơn. Đây là mô hình đối chiếu phù hợp dữ liệu dạng bảng; nó không học bằng backpropagation. So sánh cùng tập dữ liệu và độ đo giúp trả lời liệu MLP có tạo lợi ích trong bối cảnh mô phỏng này hay không.')
 link(d,'scikit-learn: MLPClassifier','https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html')
 p(d,'Random Forest trong demo dùng 300 cây, độ sâu tối đa 8 và ít nhất 10 mẫu mỗi lá. Điểm đầu ra là trung bình các xác suất lớp do từng cây ước lượng.')
 page(d,'5. Thiết kế thực nghiệm và độ đo')
 p(d,'Từ 3.000 mẫu ban đầu, chia phân tầng seed 42 thành 1.800 train, 600 validation và 600 exploratory test. Bộ 600 đã được xem ở bước thăm dò và bộc lộ recall thấp tại0,5; vì vậy không còn được gọi là test chưa từng xem. Sau khi điều chỉnh protocol, chọn mỗi ngưỡng bằng F1 validation tối đa trên lưới0,05–0,95 bước0,01; nếu hòa chọn ngưỡng cao nhất. Chọn thuật toán theo ROC-AUC validation, không chọn theo F1 test.')
 p(d,'Sau khi cố định cấu hình và chính sách ngưỡng, sinh thêm 1.000 mẫu độc lập seed 20261210 làm final holdout, có 263 mẫu hoàn. Không huấn luyện hay điều chỉnh mô hình bằng 1.000 mẫu này. Các chỉ số chính là kết quả trên final holdout;600 mẫu cũ chỉ có ý nghĩa thăm dò. Vì vẫn dùng cùng bộ sinh, đây chưa phải ngoại kiểm dữ liệu thực tế.')
 table(d,['Độ đo','Cách đọc'],[('Precision','TP/(TP+FP): trong cảnh báo hoàn, bao nhiêu là đúng.'),('Recall','TP/(TP+FN): trong đơn hoàn thực sự, phát hiện được bao nhiêu.'),('F1','2PR/(P+R): cân bằng precision và recall.'),('ROC-AUC','Khả năng xếp đơn hoàn cao hơn đơn không hoàn qua các ngưỡng.'),('Average Precision','Tóm tắt precision–recall, cần gọi đúng AP nếu tính bằng average_precision_score.'),('Confusion matrix','Hàng nhãn thật, cột nhãn dự đoán, thứ tự [0,1].')])
 p(d,'Mô hình có ROC-AUC tốt nhất chưa chắc có F1 tốt nhất ở ngưỡng đã chọn. ROC-AUC được dùng chọn thuật toán vì mục tiêu chính là xếp hạng. Mức thấp/trung bình/cao theo mốc 0,35 và0,65 là quy ước minh họa, chưa được doanh nghiệp xác nhận. Cần tách chúng khỏi ngưỡng phân loại cuối0,27.')
 link(d,'scikit-learn: đánh giá mô hình phân loại','https://scikit-learn.org/stable/modules/model_evaluation.html')
 page(d,'6. Kết quả thực nghiệm từ tệp dự án')
 p(d,'Nguồn số liệu: models/model_metrics.json. Các bảng dưới đây đọc trực tiếp tệp này khi dựng báo cáo. Không sử dụng kết quả của đề tài khác hoặc gán nhãn “dữ liệu thực tế” cho các mẫu mô phỏng.')
 table(d,['Tập','Số mẫu','Có hoàn'],[('Train',1800,468),('Validation ngoài',600,156),('Exploratory test, đã xem',600,156),('Final holdout độc lập',1000,263)])
 table(d,['Mô hình','Ngưỡng','AUC val','F1 final','AUC final'],[(name,f"{v['threshold']:.2f}",f"{v['validation']['roc_auc']:.4f}",f"{v['test']['f1']:.4f}",f"{v['test']['roc_auc']:.4f}") for name,v in m['models'].items()])
 p(d,'Random Forest được chọn vì validation ROC-AUC=0,6973 cao nhất; ngưỡng 0,27, F1 validation=0,4937. LR có AUC validation 0,6905 và MLP0,6766. Trên final, LR có F1 hơi cao hơn RF nhưng không đổi lại mô hình theo final vì điều đó làm mất tính độc lập của đánh giá.')
 table(d,['Chỉ số RF trên final','Giá trị'],[(k,f"{m[k]:.6f}") for k in ['accuracy','precision','recall','f1','roc_auc','average_precision','brier_score','log_loss']])
 p(d,'RF đạt accuracy 63,50%, recall 52,85%, precision 36,58%, F1=0,4323. Baseline luôn đoán không hoàn có accuracy 73,70% nhưng recall/F1 lớp hoàn bằng 0. Đổi ngưỡng bắt thêm đơn hoàn nhưng tạo nhiều cảnh báo nhầm; không thể gọi đây là mô hình chính xác cao. Average Precision là AP, không phải diện tích hình thang PR. Brier score không chứng minh hiệu chuẩn trên khách hàng thật.')
 p(d,'Không so sánh trực tiếp F1 cũ trên phép chia 80/20 với F1 mới trên phép chia 60/20/20 để khẳng định cải thiện do thuật toán. Hai phép chia cho các tập kiểm tra khác nhau, đồng thời mô hình và quy trình lựa chọn cũng khác. Muốn tách tác động thuật toán, phải so sánh các mô hình trong cùng bảng của protocol mới.')
 page(d,'6.1. Phân tích ma trận nhầm lẫn và đường cong')
 p(d,'Trên final 1.000 mẫu: TN496, FP241, FN124, TP139. Có380 cảnh báo hoàn nhưng chỉ 139 cảnh báo đúng. Mô hình bỏ sót124/263 đơn hoàn. ROC-AUC0,6345 thể hiện năng lực xếp hạng vừa phải trong mô phỏng, không chứng minh chất lượng cho cửa hàng thật.')
 for fn in ['confusion_matrix.png','selected_confusion_matrix.png']:
  if (ROOT/'models'/fn).exists():pic(d,ROOT/'models'/fn,'Hình 1. Ma trận nhầm lẫn Random Forest ở ngưỡng 27% trên 1.000 đơn kiểm thử cuối.',3.8);break
 p(d,'False positive là đơn không hoàn nhưng được cảnh báo hoàn, có thể làm tốn công xác nhận. False negative là đơn hoàn bị bỏ sót. Một điểm số cao không thay thế quy trình trao đổi với khách hàng. Khi bảo vệ, đọc số FN/TP thực tế trong bảng thay vì chỉ nói phần trăm chung. Một ví dụ dự đoán đúng trong demo không chứng minh toàn bộ mô hình tốt.')
 p(d,'Bản gốc Logistic Regression ở ngưỡng 0,5 có confusion matrix [[415,29],[129,27]] trên 600 mẫu: bỏ sót 129/156 đơn hoàn, recall chỉ khoảng 17,31%. Đây là vấn đề cần nhận diện trung thực. Bản nâng cấp bổ sung so sánh và validation, nhưng không biến dữ liệu giả lập thành chứng cứ kinh doanh thực tế.')
 pic(d,ROOT/'models'/'roc_pr.png','Hình 2. Đường ROC và precision–recall của ba mô hình trên tập kiểm thử cuối.')
 page(d,'7. Demo ShoeGuard và cách giải thích')
 p(d,'Ứng dụng được viết bằng Streamlit và tải pipeline đã lưu để suy luận. Các phần chính gồm dự đoán một đơn, phân tích CSV và đánh giá mô hình. Một số trường có thể hiện theo tiếng Việt trong giao diện nhưng được đổi về schema tiếng Anh trước khi đi qua pipeline. Không dùng cột returned làm đầu vào.')
 h(d,'7.1. Một đơn hàng',2)
 p(d,'Chọn loại giày, size và thanh toán; nhập lịch sử hoàn, số đơn trước, giá trị đơn, khoảng cách và giảm giá. Tỷ lệ hoàn hiển thị theo phần trăm được đổi về số trong [0,1] trước khi dự đoán. Khách mới được tính từ số đơn trước ≤2, không để hai thông tin mâu thuẫn. Sau khi bấm dự đoán, giải thích đây là điểm mô hình trên dữ liệu mô phỏng và mức rủi ro chỉ là quy tắc hiển thị.')
 h(d,'7.2. CSV nhiều đơn',2)
 p(d,'Dùng data/sample_20_orders.csv hoặc tệp mẫu được ứng dụng cung cấp. Kiểm tra đủ cột, kiểu dữ liệu và đơn vị. Các tiêu đề tỷ lệ có dấu (%) phải được chuyển theo phần trăm rõ ràng; với schema tiếng Anh customer_return_rate dùng số thập phân từ 0 đến 1 theo hướng dẫn hiện hành. Không trộn hai quy ước trong cùng cột. Có thể lọc mức rủi ro, sắp xếp và tải kết quả; kết quả không tự động liên hệ hay từ chối khách hàng.')
 h(d,'7.3. What-if',2)
 p(d,'Chức năng đổi một yếu tố giữ các yếu tố còn lại để so sánh đầu ra của mô hình. Khi thay số đơn trước, cần cập nhật đồng thời is_new_customer để giữ tính nhất quán. Chênh lệch 0,1 của điểm số được đọc là 10 điểm phần trăm, không phải tăng 10% tương đối. Kịch bản không chứng minh thay phương thức thanh toán sẽ làm giảm hoàn đơn thật.')
 if (ROOT/'models'/'demo_capture.png').exists():
  page(d,'7.4. Kết quả dự đoán trong giao diện')
  pic(d,ROOT/'models'/'demo_capture.png','Hình 3. ShoeGuard phân tích đơn Sneaker mặc định. Điểm 26,4% nằm dưới ngưỡng 27%.',5)
  p(d,'Khi bảo vệ, xem cả điểm đầu ra, nhãn nhị phân và khuyến nghị. Mở mục thay đổi một yếu tố để so sánh thêm một trường hợp. Với Random Forest, ứng dụng hỗ trợ so sánh đầu ra giữa các kịch bản.')
 page(d,'8. Tái lập, kiểm tra và giới hạn')
 h(d,'8.1. Các tệp cần giữ',2)
 table(d,['Tệp','Vai trò'],[('train_model.py','Sinh dữ liệu, chia tập, học và ghi kết quả.'),('models/best_return_risk_model.joblib','Pipeline đã học; tên best theo tiêu chí validation.'),('models/model_metrics.json','Bản ghi chỉ số thực nghiệm.'),('data/raw/shoe_orders.csv','Dữ liệu mô phỏng, không phải dữ liệu cửa hàng.'),('app.py','Ứng dụng dự đoán và CSV.'),('requirements.txt','Thư viện; dùng phiên bản đã kiểm tra.'),('README.md / run_demo.bat','Hướng dẫn và khởi động nếu có trong bản bàn giao.')])
 p(d,'Để tái lập, mở terminal tại thư mục dự án, tạo môi trường ảo, cài requirements.txt rồi chạy python train_model.py. Kiểm tra JSON, mô hình và các biểu đồ sau huấn luyện; sau đó chạy python -m streamlit run app.py. Không tải một mô hình joblib từ nguồn không tin cậy. Nếu huấn luyện lại, chạy build_shoe_report.py để cập nhật báo cáo và không sửa số liệu Word tách rời JSON.')
 h(d,'8.2. Giới hạn quan trọng',2)
 p(d,'Demo đã được chạy trong Edge với ba luồng chính. Một đơn được phân tích và thử thay một yếu tố. Tệp CSV mẫu cho 20 dòng kết quả tải xuống, trong đó 11 đơn có nhãn dự đoán hoàn. Tab đánh giá hiển thị bảng ba mô hình và số liệu kiểm thử cuối. Các trường hợp CSV sai kiểu, sai miền giá trị, thiếu trường và trùng tiêu đề được kiểm tra riêng.')
 p(d,'Dữ liệu mô phỏng dùng công thức do nhóm chọn, nên kết quả chủ yếu phản ánh mức phù hợp với giả định sinh. Không có lịch sử cửa hàng, lý do hoàn, dữ liệu thời gian hay định danh khách để kiểm tra phân phối thực. Bộ sinh chưa kiểm tra quan hệ giữa tỷ lệ hoàn và số đơn lịch sử; một khách chỉ có một đơn trước có thể được gán tỷ lệ liên tục bất kỳ. Điều này cần sửa theo số lần hoàn/số đơn nếu xây dữ liệu thật.')
 p(d,'Khoảng nhập giao diện có thể rộng hơn miền train; dự đoán ngoài miền cần cảnh báo. Mô hình chưa được kiểm thử độc lập tại cửa hàng, chưa hiệu chuẩn trên dữ liệu thật và chưa có đánh giá chi phí hoặc công bằng. Không dùng demo để chặn COD, áp phí hoặc phân biệt đối xử khách hàng tự động.')
 page(d,'9. Kết luận và hướng phát triển')
 p(d,'ShoeGuard minh họa đầy đủ luồng dữ liệu → tiền xử lý → mô hình → đánh giá → giao diện. Phần thực nghiệm giúp so sánh thuật toán theo một tiêu chí rõ ràng và phân biệt điểm số với nhãn. Đóng góp chính của bài là thiết kế pipeline tái lập và giải thích đúng hạn chế của mô hình, không phải chứng minh cửa hàng đã giảm tỷ lệ hoàn.')
 p(d,'Để triển khai thật, bước đầu tiên là thiết kế bảng dữ liệu có order_id, customer_id, thời điểm đặt/giao/hoàn và thời hạn xác nhận nhãn. Tính mọi lịch sử bằng dữ liệu quá khứ trước đơn mới; chia theo thời gian, nhóm khách và sản phẩm; đo baseline nghiệp vụ. Sau đó mới chọn ngưỡng bằng chi phí, hiệu chuẩn điểm số và làm thử nghiệm can thiệp có đối chứng để đánh giá hành động chăm sóc.')
 h(d,'Tài liệu tham khảo',2)
 for label,url in [
 ('Perceptron đa tầng, Bài 3-1','https://drive.google.com/file/d/1y7uEl-LqvCv0rqgeDEuNTsVdINj4aGYZ/view'),
 ('MLP – Huấn luyện, tài liệu môn Học máy nâng cao','https://drive.google.com/file/d/1XbQmINP2I8svVyXA65y9rUfLDzH9ps1O/view'),
 ('MLP – Hàm mất mát, tài liệu môn học','https://drive.google.com/file/d/1hvuiodj9jUa6GRRY_aFegvZ-eCp0Kj8U/view'),
 ('MLP – Hàm kích hoạt và đạo hàm, Bài 3-4','https://drive.google.com/file/d/1ML57gNv46azHjjdI6kD2WH25-SGg99OU/view'),
 ('MLP – Ứng dụng, Bài 4, slide 2 về train, validation và test','https://drive.google.com/file/d/15x18O7dewjIWZZn39fraifG7zlpss2t4/view'),
 ('Nguyễn Thanh Tuấn, Deep Learning cơ bản, bản 2','https://drive.google.com/file/d/1qL0wsLX6atwmUmVGxYRIX9487UCNmasq/view'),
 ('Forecasting e-commerce consumer returns, tổng quan nghiên cứu','https://doi.org/10.1007/s11301-024-00436-x'),
 ('Proactive Return Prediction in Online Fashion Retail Using Heterogeneous Graph Neural Networks','https://doi.org/10.3390/electronics13071398')]:link(d,label,url)
 p(d,'Đối chiếu nguồn và kiểm tra bản demo ngày 11/12/2026. Các số liệu đơn hàng trong báo cáo lấy từ bộ sinh và kết quả chạy mã dự án.')
 d.save(ROOT/'Bao_cao_ShoeGuard.docx')

def guide(m):
 d=setup();d.add_heading('Hướng dẫn triển khai và bảo vệ ShoeGuard',0)
 p(d,'Kịch bản gợi ý 9 phút kèm phần hỏi đáp. Dùng đúng bản app và model_metrics.json đi cùng báo cáo. Trước khi trình bày, điền thông tin nhóm và tự chạy chương trình trên máy của mình. Không dùng các số liệu của đề tài khách hàng rời bỏ hoặc bộ dữ liệu khác.')
 h(d,'1. Thứ tự chuẩn bị',2)
 p(d,'Đọc train_model.py để chỉ ra hàm sinh dữ liệu, công thức logit và cách rút Bernoulli. Đọc Pipeline để hiểu OneHotEncoder và StandardScaler chỉ fit trên train. Chạy huấn luyện, kiểm tra JSON và mở app. Chọn trước một đơn có điểm thấp và một đơn cao; thử CSV mẫu và lưu kết quả. Chuẩn bị ảnh màn hình và bảng số liệu làm phương án dự phòng.')
 table(d,['Nội dung','Tự kiểm tra'],[('Nguồn dữ liệu','3.000 đơn mô phỏng ban đầu và 1.000 đơn mô phỏng kiểm thử cuối.'),('Mô hình','Random Forest có ROC-AUC validation cao nhất là 0,6973.'),('Đánh giá','Recall 52,85%, precision 36,58%, F1 0,4323 trên tập kiểm thử cuối.'),('Ngưỡng','Ngưỡng phân loại 27%. Mốc ưu tiên xử lý 35% và 65%.'),('Giao diện','Biết đơn vị tỷ lệ hoàn, tiền và khoảng cách.'),('Giới hạn','Tính lịch sử theo thời điểm và giải thích đúng kết quả kịch bản.')])
 page(d,'2. Kịch bản thuyết trình 9 phút')
 table(d,['Thời gian','Nội dung trình bày'],[('0:00–0:45','“Nhóm xây dựng ShoeGuard để minh họa dự đoán rủi ro hoàn đơn giày trực tuyến. Dữ liệu hiện là mô phỏng, chưa phải dữ liệu doanh nghiệp.”'),('0:45–1:45','Giới thiệu9 đầu vào và nhãn returned. Nói rõ lịch sử chỉ được dùng từ quá khứ, giá trị tiềnVNĐ, tỷ lệ hoàn0–1.'),('1:45–2:45','Giải thích logit sinh nhãn và Bernoulli. Vì dữ liệu có nhiễu, cùng đặc trưng không bảo đảm cùng nhãn.'),('2:45–4:00','Trình bày one-hot, chuẩn hóa, Logistic Regression, MLP, Random Forest; giải thích backpropagation khác Adam.'),('4:00–5:00','Nêu train/validation/test và tiêu chí chọn trước khi xem test. Mở bảng kết quả cuối, đọc số thực tế.'),('5:00–7:15','Demo một đơn → điểm rủi ro; thử what-if; tải CSV mẫu, lọc và xuất kết quả.'),('7:15–8:15','Mở confusion matrix, giải thích FN/FP và giới hạn xác suất. Nêu sự khác nhau giữa ngưỡng nhãn và mức nghiệp vụ.'),('8:15–9:00','Kết luận: pipeline tái lập; hướng tiếp theo là dữ liệu cửa hàng thật, chia theo thời gian và đánh giá chi phí.')])
 p(d,'Chỉ đọc một vài số quan trọng trong bảng mới; không đọc hết JSON. Khi được hỏi “có chạy thật chưa”, mở mô hình, log kiểm tra và một dự đoán. Khi được hỏi “có áp dụng ngay được không”, trả lời chưa có chứng cứ trên dữ liệu thật.')
 page(d,'3. Demo từng bước và xử lý sự cố')
 h(d,'3.1. Khởi động',2)
 p(d,'Mở thư mục chứa app.py, train_model.py và models. Nhấp đúp run_demo.bat và mở http://127.0.0.1:8502. Khi cài trên máy mới, tạo môi trường Python 3.11, cài requirements.txt rồi chạy train_model.py bằng cùng môi trường với ứng dụng. README.md có các lệnh PowerShell đầy đủ.')
 h(d,'3.2. Một đơn và what-if',2)
 p(d,'Dùng giá trị nằm trong miền train. Lịch sử hoàn80% tương ứng0,8 trong model. Bấm dự đoán và đọc điểm số; giải thích mức thấp/trung bình/cao là quy ước. Thử thay tỷ lệ hoàn hoặc phương thức thanh toán. Nói rõ đây là so sánh theo hàm dự đoán, không phải tác động thực tế đã được thử nghiệm. Nếu đổi số đơn trước, trạng thái khách mới phải được cập nhật theo.')
 h(d,'3.3. CSV và kết quả',2)
 p(d,'Dùng file sample_20_orders.csv trước khi thử file khác. Kiểm tra đủ 9 cột; returned nếu có phải được bỏ khỏi đầu vào. Không trộn tỷ lệ phần trăm và số thập phân trong một cột. Sau dự đoán, lọc rủi ro cao, sắp xếp, tải toàn bộ kết quả. Mở tab đánh giá để cho thấy chỉ số trên test, không dùng chỉ 20 đơn đang hiển thị làm chất lượng tổng thể.')
 h(d,'3.4. Dự phòng',2)
 p(d,'Nếu app lỗi, đọc terminal và kiểm tra môi trường/đường dẫn. Không huấn luyện lại trong buổi bảo vệ nếu chưa biết nguyên nhân. Mở ảnh màn hình, JSON và biểu đồ đã lưu để tiếp tục giải thích. Ghi nhận lỗi kỹ thuật thay vì cho rằng demo vẫn chạy khi không có bằng chứng.')
 page(d,'4. Câu hỏi lý thuyết thường gặp')
 for q,a in [
 ('Dữ liệu này lấy từ cửa hàng nào?','Không có cửa hàng nguồn. Mã generate_shoe_orders sinh dữ liệu bằng phân phối và công thức giả định. Đây là giới hạn quan trọng nhất.'),
 ('Tại sao Logistic Regression là baseline phù hợp?','Logit sinh nhãn là tổ hợp tuyến tính của vài đặc trưng. LR có dạng gần đúng cơ chế sinh; MLP không nhất thiết thắng.'),
 ('MLP học bằng cách nào?','Forward tính đầu ra; cross-entropy đo sai khác; backpropagation tính gradient; Adam cập nhật trọng số. Mỗi khái niệm có vai trò riêng.'),
 ('Tại sao chuẩn hóa số và one-hot nhóm?','Chuẩn hóa giúp tối ưu mạng; one-hot không áp thứ tự giả lên loại giày và thanh toán. Cả hai được fit trên train trong pipeline.'),
 ('Giải thích hệ số có phải SHAP không?','Không. Với LR, phần đóng góp là wⱼx′ⱼ trên log-odds. Không phải phần trăm xác suất hay nguyên nhân hoàn. MLP/RF cần cách giải thích khác.'),
 ('Khách hoàn nhiều mà một đơn không hoàn thì model sai?','Có thể đó là một sự kiện ít khả năng nhưng vẫn xảy ra. Xác suất/điểm số không phải lời khẳng định từng đơn. Cần đánh giá trên tập lớn.'),
 ('Có thể nói đổi COD sang chuyển khoản sẽ giảm hoàn không?','Chỉ thấy điểm model thay đổi theo giả định dữ liệu. Muốn kết luận tác động thật cần nghiên cứu can thiệp hoặc thiết kế nhân quả.')]:h(d,q,2);p(d,a)
 page(d,'5. Câu hỏi thực nghiệm và giới hạn')
 for q,a in [
 ('Tại sao phải có validation ngoài?','Dùng validation để chọn mô hình; test chỉ dùng đánh giá sau lựa chọn. Chọn theo test sẽ làm kết quả thiên lệch.'),
 ('Tại sao chọn ROC-AUC mà F1 không cao?','ROC-AUC đo xếp hạng qua nhiều ngưỡng; F1 đo nhãn tại ngưỡng cụ thể. Hai đại lượng không giống nhau. Phải đọc cả hai và công bố tiêu chí trước.'),
 ('Tại sao có các mốc 27%, 35% và 65%?','27% là ngưỡng phân loại mô hình đã chọn theo F1 validation. 35% và 65% là hai mốc chia mức ưu tiên trên giao diện cho mục đích minh họa.'),
 ('Kết quả mới hơn bản cũ có chứng minh model tốt hơn không?','Không nếu khác cách chia. Bản cũ80/20 và bản mới60/20/20 có test khác nhau; chỉ nên so sánh thuật toán trong cùng protocol mới.'),
 ('Rò rỉ dữ liệu nghiêm trọng nhất là gì?','Tính tỷ lệ hoàn lịch sử bằng các đơn tương lai hoặc đơn đang dự đoán. Dữ liệu thật phải tổng hợp theo thời điểm trước khi ra quyết định.'),
 ('Ứng dụng có thể từ chối đơn rủi ro cao không?','Demo chưa có chứng cứ để tự động từ chối. Nó chỉ minh họa hỗ trợ xem xét; cần kiểm chứng, chi phí và chính sách bảo vệ khách hàng.'),
 ('Làm gì để cải thiện đúng hướng?','Thu dữ liệu thật có thời gian và định danh; định nghĩa nhãn và cửa sổ quan sát; chia theo thời gian/khách; hiệu chuẩn và đánh giá chi phí trước tối ưu mô hình.')]:h(d,q,2);p(d,a)
 p(d,'Điểm cần nhớ: trình bày rõ dữ liệu mô phỏng, số liệu thật của lần chạy, phân biệt độ đo và ngưỡng; không hứa điểm cao hoặc tính ứng dụng doanh nghiệp chỉ dựa trên demo.')
 d.save(ROOT/'Huong_dan_bao_ve_ShoeGuard.docx')

if __name__=='__main__':
 metrics=json.loads((ROOT/'models/model_metrics.json').read_text(encoding='utf-8'))
 report(metrics);guide(metrics)
 print('Created Bao_cao_ShoeGuard.docx and Huong_dan_bao_ve_ShoeGuard.docx')
