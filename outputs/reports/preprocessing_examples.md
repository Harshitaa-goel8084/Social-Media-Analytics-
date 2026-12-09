# Before-and-after preprocessing examples

## SYN-01011

**Before:** I have been shopping here for 8 years. Value for money, I saved Rs 2499. Counterfeit item sold as genuine. The app is easy to use and payment via UPI was smooth. Totally disappointed.

**Tokens:** `['mixed', 'feelings', '.', 'i', 'have', 'been', 'shopping', 'here', 'for', '8', 'years', '.', 'value', 'for', 'money', ',', 'i', 'saved', 'rs', '2499.', 'counterfeit', 'item', 'sold', 'as', 'genuine', '.', 'the', 'app', 'is', 'easy']`

**Negation marked, stopwords removed:** `['mixed', 'feelings', 'shopping', 'years', 'value', 'money', 'saved', 'rs', 'counterfeit', 'item', 'sold', 'genuine', 'easy', 'use', 'payment', 'via', 'upi', 'smooth', 'totally', 'disappointed']`

**After (lemmatised):** mixed feeling shop year value money save rs counterfeit item sell genuine easy use payment via upi smooth totally disappointed

## SYN-00333

**Before:** Support agents disconnect the chat. Same product is cheaper on other sites. Wow, what an amazing service, waited 18 days for nothing.

**Tokens:** `['needs', 'improvement', '.', 'support', 'agents', 'disconnect', 'the', 'chat', '.', 'same', 'product', 'is', 'cheaper', 'on', 'other', 'sites', '.', 'wow', ',', 'what', 'an', 'amazing', 'service', ',', 'waited', '18', 'days', 'for', 'nothing', '.']`

**Negation marked, stopwords removed:** `['needs', 'improvement', 'support', 'agents', 'disconnect', 'chat', 'product', 'cheaper', 'sites', 'wow', 'amazing', 'service', 'waited', 'days']`

**After (lemmatised):** need improvement support agent disconnect chat product cheap sit wow amazing service wait day

## SYN-02398

**Before:** Fraud

**Tokens:** `['fraud', 'and', 'cheating', '.', 'fraud']`

**Negation marked, stopwords removed:** `['fraud', 'cheating', 'fraud']`

**After (lemmatised):** fraud cheating fraud
