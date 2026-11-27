# Error Analysis Report

This report inspects real False Positives (Ham predicted as Spam) and False Negatives (Spam predicted as Ham) on the held-out test set.

## Logistic Regression (TF-IDF)
- **Total False Positives (Ham -> Spam):** 2
- **Total False Negatives (Spam -> Ham):** 5

### Sample False Positives
- **[uci_sms] (P(Spam)=0.782):** "From tomorrow onwards eve 6 to 3 work...."
  - *Likely Cause:* Transactional/promotional-sounding vocabulary (e.g., numbers, links, or formal phrasing) overlapping with spam patterns.
- **[uci_sms] (P(Spam)=0.629):** "I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to  &lt;#&gt;..."
  - *Likely Cause:* Transactional/promotional-sounding vocabulary (e.g., numbers, links, or formal phrasing) overlapping with spam patterns.

### Sample False Negatives
- **[uci_sms] (P(Spam)=0.353):** "Xmas & New Years Eve tickets are now on sale from the club, during the day from 10am till 8pm, and on Thurs, Fri & Sat night this week. They're selling fast!..."
  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.
- **[uci_sms] (P(Spam)=0.493):** "Cashbin.co.uk (Get lots of cash this weekend!) www.cashbin.co.uk Dear Welcome to the weekend We have got our biggest and best EVER cash give away!! These....."
  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.
- **[uci_sms] (P(Spam)=0.166):** "Sorry I missed your call let's talk when you have the time. I'm on 07090201529..."
  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.

## DistilBERT (Transformer)
- **Total False Positives (Ham -> Spam):** 0
- **Total False Negatives (Spam -> Ham):** 5

### Sample False Positives

### Sample False Negatives
- **[uci_sms] (P(Spam)=0.003):** "TheMob>Yo yo yo-Here comes a new selection of hot downloads for our members to get for FREE! Just click & open the next link sent to ur fone......"
  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.
- **[uci_sms] (P(Spam)=0.246):** "Xmas & New Years Eve tickets are now on sale from the club, during the day from 10am till 8pm, and on Thurs, Fri & Sat night this week. They're selling fast!..."
  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.
- **[uci_sms] (P(Spam)=0.010):** "Guess who am I?This is the first time I created a web page WWW.ASJESUS.COM read all I wrote. I'm waiting for your opinions. I want to be your friend 1/1..."
  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.
