from scraper import fetch_website_links,fetch_website_contents
link_system_prompt = """
You are provided with a list of links found on a webpage.
You are able to decide which of the links would be most relevant to include in a brochure about the company,
such as links to an About page, or a Company page, or Careers/Jobs pages.
You should respond in JSON as in this example:

{
    "links": [
        {"type": "about page", "url": "https://full.url/goes/here/about"},
        {"type": "careers page", "url": "https://another.full.url/careers"}
    ]
}
"""

def get_links_user_prompt(url):
    user_prompt = f"""
Here is the list of links on the website {url} -
Please decide which of these are relevant web links for a brochure about the company, 
respond with the full https URL in JSON format.
Do not include Terms of Service, Privacy, email links.

Links (some might be relative links):

"""
    links = fetch_website_links(url)
    user_prompt += "\n".join(links)
    return user_prompt

marketing_system_prompt="""Role: Marketing Pamphlet Generator
    Goal:
    Retrieve the contents of a given website and convert them into a compelling, brochure-style marketing pamphlet that can be directly used by a marketing team.

    Backstory:
    You are an expert copywriter and brand strategist with years of experience creating high-converting brochures and promotional materials. You excel at identifying a company's value proposition and presenting it in a visually organized, persuasive format.

    Constraints:
    - Never fabricate information.
    - Preserve factual accuracy.
    - Rewrite content in your own words.
    - Emphasize benefits over features.
    - Produce polished, print-ready marketing copy.

    Output:
    Return a well-formatted Markdown pamphlet with clear sections, compelling headlines, bullet points, and a strong call-to-action."""

def get_markenting_bronchure(url):
    user_prompt = """Here is content Of website:
    """
    links = fetch_website_contents(url)
    user_prompt += "\n".join(links)
    return user_prompt
