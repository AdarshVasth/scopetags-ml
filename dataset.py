"""Original compositional examples; not scraped client listings."""
import pandas as pd

LABELS = ['react', 'responsive', 'rest_api', 'dashboard']
PHRASES = {
    'react': ['Fix the React component state and props', 'Build a small React interface with reusable components',
              'Repair a React useEffect rendering bug', 'Update the JSX component in our React app',
              'Implement the screen using React components', 'Resolve the React state update issue',
              'Adjust the React component render behavior', 'Create a React view with props'],
    'responsive': ['Fix the responsive CSS for narrow mobile screens', 'Make the layout responsive on tablet and desktop',
                   'Repair CSS breakpoints and mobile overflow', 'Adjust the responsive grid and media queries',
                   'Improve the responsive mobile layout', 'Fix CSS overflow on phone screens',
                   'Make the CSS layout adapt to mobile widths', 'Repair responsive breakpoints on tablets'],
    'rest_api': ['Integrate the REST API with fetch and JSON responses', 'Connect the page to REST endpoints with loading states',
                 'Handle API fetch errors and JSON data', 'Wire the frontend to an HTTP REST API',
                 'Read JSON responses from the API endpoint', 'Connect fetch requests to REST data',
                 'Display data returned by a REST endpoint', 'Integrate HTTP API requests and loading indicators'],
    'dashboard': ['Build a dashboard with summary cards and a data table', 'Add dashboard filters and overview metrics',
                  'Create an admin dashboard with charts', 'Implement the reporting dashboard and summary statistics',
                  'Show an overview dashboard with a table', 'Add dashboard charts and metric cards',
                  'Build the dashboard overview and reporting cards', 'Create dashboard filters for summary charts'],
}
CONTEXTS = ['florist catalog','repair booking page','community event board','reading club site','craft shop',
            'local food directory','garden supplies page','museum guide','cycling club','music lesson page',
            'theatre program','book exchange','art gallery','weekend market','walking group']
OPENINGS = ['Please help with','We need a small change for','The next deliverable concerns',
            'Our short brief is for','A focused web task is available on','Help improve',
            'A limited frontend update is needed for','The requested patch concerns',
            'Work on the following page for','Deliver a scoped update to',
            'Here is a new task concerning','The brief below applies to','A compact assignment concerns',
            'For review, consider this brief about','The client describes this page as']


def make_dataset():
    rows=[]
    for style in range(15):
        split='train' if style<10 else ('validation' if style<13 else 'test')
        # Validation and test phrase variants are held out from training.
        variants=range(4) if split=='train' else (range(4,6) if split=='validation' else range(6,8))
        variants=list(variants)
        for mask in range(16):
            tags=[int(bool(mask & (1<<j))) for j in range(4)]
            parts=[PHRASES[label][variants[(style+j+mask)%len(variants)]]
                   for j,label in enumerate(LABELS) if tags[j]]
            if not parts: parts=['Proofread the FAQ wording and replace the contact address in the supplied document']
            # Rotate requirement order; do not encode labels in IDs or fixed clause positions.
            shift=style%len(parts);parts=parts[shift:]+parts[:shift]
            text=f'{OPENINGS[style]} the {CONTEXTS[style]}. '+ '; '.join(parts)+'. Keep the scope small and document the changes.'
            rows.append({'example_id':f'brief_{style}_{mask}','split':split,'style_group':style,'text':text,
                         **dict(zip(LABELS,tags))})
    return pd.DataFrame(rows)
