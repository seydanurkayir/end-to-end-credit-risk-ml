# end-to-end-credit-risk-ml


"""
Veri Kümesi Hakkında
Risk Değerlendirmesi ve Kredi Onay Modelleme için Sentetik Veri Kümesi

Bu sentetik veri kümesi, risk değerlendirme modellerinin geliştirilmesini
kolaylaştırmak amacıyla oluşturulmuş 20.000 kişisel ve finansal veri kaydı
içermektedir. Veri kümesi iki temel amaç için kullanılabilir:

1. Risk Skoru Regresyonu:
   Her bireyin kredi temerrüdü veya finansal istikrarsızlık olasılığıyla
   ilişkili sürekli bir risk skorunu tahmin etmek.

2. İkili Sınıflandırma:
   Bir kredi başvurusunun onaylanıp onaylanmayacağını (kabul/red) belirlemek.

Veri kümesi; demografik bilgiler, kredi geçmişi, istihdam durumu, gelir
seviyeleri, mevcut borçlar ve diğer ilgili finansal metrikler gibi geniş bir
özellik yelpazesi içerir.

Veri Kümesinde Bulunan Sütunlar:

- ApplicationDate: Kredi başvuru tarihi
- Age: Başvuranın yaşı
- AnnualIncome: Yıllık gelir
- CreditScore: Kredi notu
- EmploymentStatus: İstihdam durumu
- EducationLevel: En yüksek eğitim seviyesi
- Experience: İş deneyimi
- LoanAmount: Talep edilen kredi tutarı
- LoanDuration: Kredi geri ödeme süresi
- MaritalStatus: Medeni durum
- NumberOfDependents: Bakmakla yükümlü olunan kişi sayısı
- HomeOwnershipStatus: Ev sahipliği durumu
- MonthlyDebtPayments: Aylık borç ödemeleri
- CreditCardUtilizationRate: Kredi kartı kullanım oranı
- NumberOfOpenCreditLines: Açık kredi hesaplarının sayısı
- NumberOfCreditInquiries: Yapılan kredi sorgulaması sayısı
- DebtToIncomeRatio: Borcun gelire oranı
- BankruptcyHistory: İflas geçmişi
- LoanPurpose: Kredinin amacı
- PreviousLoanDefaults: Önceki kredi temerrütleri
- PaymentHistory: Ödeme geçmişi
- LengthOfCreditHistory: Kredi geçmişi süresi
- SavingsAccountBalance: Tasarruf hesabı bakiyesi
- CheckingAccountBalance: Vadesiz hesap bakiyesi
- TotalAssets: Toplam varlıklar
- TotalLiabilities: Toplam yükümlülükler
- MonthlyIncome: Aylık gelir
- UtilityBillsPaymentHistory: Fatura ödeme geçmişi
- JobTenure: İşte çalışma süresi
- NetWorth: Net değer
- BaseInterestRate: Temel faiz oranı
- InterestRate: Uygulanan faiz oranı
- MonthlyLoanPayment: Aylık kredi taksiti
- TotalDebtToIncomeRatio: Toplam borcun gelire oranı
- LoanApproved: Kredi onay durumu
- RiskScore: Risk değerlendirme skoru
"""
