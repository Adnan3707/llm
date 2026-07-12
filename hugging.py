from api_call import advanced_generation_with_prompts,simple_text_generation,custom_generation_with_prompts,custom_generation_with_prompts_stream
from scraper import fetch_website_links,fetch_website_contents
from prompt import link_system_prompt,get_links_user_prompt,get_markenting_bronchure,marketing_system_prompt
# print(advanced_generation_with_prompts())
# print(simple_text_generation('predict next 1,2,4 ...'))
# print(fetch_website_links("https://edwarddonner.com"))
# print(custom_generation_with_prompts(link_system_prompt,get_links_user_prompt("https://edwarddonner.com")))
print(custom_generation_with_prompts_stream(marketing_system_prompt,get_markenting_bronchure("https://edwarddonner.com")))