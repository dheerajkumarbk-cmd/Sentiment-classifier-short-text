import os
import random
import pandas as pd

# 100 positive, 100 negative, 100 neutral templates/words
positive_words = ['great', 'awesome', 'fantastic', 'excellent', 'love', 'amazing', 'superb', 'wonderful', 'perfect', 'brilliant']
positive_nouns = ['product', 'service', 'experience', 'quality', 'value', 'app', 'design', 'support']
positive_templates = [
    'I {} this {}!',
    'This {} is {}.',
    'Absolutely {} {}.',
    'Highly recommend this {}.',
    'What a {} {}!'
]

negative_words = ['terrible', 'awful', 'horrible', 'bad', 'hate', 'disappointing', 'poor', 'useless', 'garbage', 'broken']
negative_nouns = ['product', 'service', 'experience', 'quality', 'value', 'app', 'design', 'support', 'item']
negative_templates = [
    'I {} this {}!',
    'This {} is {}.',
    'Absolutely {} {}.',
    'Do not buy this {}.',
    'What a {} {}!'
]

neutral_words = ['okay', 'average', 'fine', 'standard', 'normal', 'expected', 'moderate', 'fair']
neutral_nouns = ['product', 'service', 'experience', 'quality', 'value', 'app', 'design', 'support', 'item']
neutral_templates = [
    'It is an {} {}.',
    'This {} is just {}.',
    'An {} {}.',
    'The {} is {}.',
    'I received the {}.'
]

data = []
love_words = ['love', 'enjoy', 'like']
hate_words = ['hate', 'dislike', 'regret buying']

# Generate positive
for _ in range(105):
    template = random.choice(positive_templates)
    word = random.choice(positive_words)
    noun = random.choice(positive_nouns)
    
    if template == 'I {} this {}!': text = f'I {random.choice(love_words)} this {noun}!'
    elif template == 'This {} is {}.': text = f'This {noun} is {word}.'
    elif template == 'Absolutely {} {}.': text = f'Absolutely {word} {noun}.'
    elif template == 'Highly recommend this {}.': text = f'Highly recommend this {noun}.'
    elif template == 'What a {} {}!': text = f'What a {word} {noun}!'
    else: text = template
    data.append({'text': text, 'label': 'positive'})

# Generate negative
for _ in range(105):
    template = random.choice(negative_templates)
    word = random.choice(negative_words)
    noun = random.choice(negative_nouns)
    
    if template == 'I {} this {}!': text = f'I {random.choice(hate_words)} this {noun}!'
    elif template == 'This {} is {}.': text = f'This {noun} is {word}.'
    elif template == 'Absolutely {} {}.': text = f'Absolutely {word} {noun}.'
    elif template == 'Do not buy this {}.': text = f'Do not buy this {noun}.'
    elif template == 'What a {} {}!': text = f'What a {word} {noun}!'
    else: text = template
    data.append({'text': text, 'label': 'negative'})

# Generate neutral
for _ in range(105):
    template = random.choice(neutral_templates)
    word = random.choice(neutral_words)
    noun = random.choice(neutral_nouns)
    
    if template == 'It is an {} {}.': text = f'It is an {word} {noun}.'
    elif template == 'This {} is just {}.': text = f'This {noun} is just {word}.'
    elif template == 'An {} {}.': text = f'An {word} {noun}.'
    elif template == 'The {} is {}.': text = f'The {noun} is {word}.'
    elif template == 'I received the {}.': text = f'I received the {noun}.'
    else: text = template
    data.append({'text': text, 'label': 'neutral'})

# Add some social media / messy text
messy_texts = [
    ('lmao this app is 🔥🔥🔥 love it', 'positive'),
    ('omg worst customer support ever @company 😡', 'negative'),
    ('meh, its ok I guess #whatever', 'neutral'),
    ('https://example.com check this out, absolutely fantastic read!', 'positive'),
    ('why is the server down again??? so annoying!!!', 'negative'),
    ('just installed the new update.', 'neutral'),
    ('GREAT value for the price!!!!', 'positive'),
    ('terrible, broke after 2 days. do not recommend.', 'negative'),
    ('The package arrived yesterday.', 'neutral'),
    ('Wow! Just wow! 🤩', 'positive'),
    ('This is completely useless garbage.', 'negative'),
    ('It works as described.', 'neutral')
]
for text, label in messy_texts:
    data.append({'text': text, 'label': label})

random.shuffle(data)
os.makedirs('data', exist_ok=True)
pd.DataFrame(data).to_csv('data/sentiment_dataset.csv', index=False)
print('Dataset created with', len(data), 'rows')
