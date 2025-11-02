import cv2
import numpy as np

def detect_line_position(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    
    edges = cv2.Canny(blurred, 100, 150)
    
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                           minLineLength=50, maxLineGap=10)
    
    height, width = image.shape[:2]
    
    if lines is not None:
        all_centers = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            all_centers.append((center_x, center_y))
        
        if all_centers:
            avg_center_x = sum(x for x, _ in all_centers) / len(all_centers)
            avg_center_y = sum(y for _, y in all_centers) / len(all_centers)
            
            position = {
                'x': 'left' if avg_center_x < width/3 else 'right' if avg_center_x > 2*width/3 else 'center',
                'y': 'top' if avg_center_y < height/3 else 'bottom' if avg_center_y > 2*height/3 else 'middle'
            }
            return position, edges, lines
    
    return None, edges, None

def detect_object_position(image, mask):
    binary = (mask > 0.5).astype(np.uint8)
    
    contours, _ = cv2.findContours(binary, 
                                  cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        max_contour = max(contours, key=cv2.contourArea)
        
        x, y, w, h = cv2.boundingRect(max_contour)
        
        center_x = x + w/2
        center_y = y + h/2
        
        height, width = image.shape[:2]
        
        position = {
            'x': 'left' if center_x < width/3 else 'right' if center_x > 2*width/3 else 'center',
            'y': 'top' if center_y < height/3 else 'bottom' if center_y > 2*height/3 else 'middle'
        }
        
        return position, contours
    
    return None, None



def generate_position_description(position_dict, defect_type):
    category_mapping = {
        '线头': 'loose thread',
        '断经': 'warp breakage',
        '短纬': 'short weft',
        '并纬': 'double weft',
        '线头断经': 'thread and warp breakage'
    }
    
    if defect_type in category_mapping:
        defect_type = category_mapping[defect_type]
    
    templates = {
        'loose thread': {
            'center-middle': 'loose thread defect in the center of the fabric',
            'left-middle': 'loose thread defect on the left side',
            'right-middle': 'loose thread defect on the right side',
            'center-top': 'loose thread defect at the top center',
            'center-bottom': 'loose thread defect at the bottom center',
            'left-top': 'loose thread defect in the top left corner',
            'right-top': 'loose thread defect in the top right corner',
            'left-bottom': 'loose thread defect in the bottom left corner',
            'right-bottom': 'loose thread defect in the bottom right corner'
        },
        'warp breakage': {
            'center-middle': 'vertical warp breakage in the center',
            'left-middle': 'vertical warp breakage on the left side',
            'right-middle': 'vertical warp breakage on the right side',
            'center-top': 'vertical warp breakage starting from the top',
            'center-bottom': 'vertical warp breakage starting from the bottom',
            'left-top': 'vertical warp breakage in the top left area',
            'right-top': 'vertical warp breakage in the top right area',
            'left-bottom': 'vertical warp breakage in the bottom left area',
            'right-bottom': 'vertical warp breakage in the bottom right area'
        },
        'short weft': {
            'center-middle': 'horizontal short weft defect in the center',
            'left-middle': 'horizontal short weft defect on the left side',
            'right-middle': 'horizontal short weft defect on the right side',
            'center-top': 'horizontal short weft defect near the top',
            'center-bottom': 'horizontal short weft defect near the bottom',
            'left-top': 'horizontal short weft defect in the top left area',
            'right-top': 'horizontal short weft defect in the top right area',
            'left-bottom': 'horizontal short weft defect in the bottom left area',
            'right-bottom': 'horizontal short weft defect in the bottom right area'
        },
        'double weft': {
            'center-middle': 'parallel double weft lines in the center',
            'left-middle': 'parallel double weft lines on the left side',
            'right-middle': 'parallel double weft lines on the right side',
            'center-top': 'parallel double weft lines near the top',
            'center-bottom': 'parallel double weft lines near the bottom',
            'left-top': 'parallel double weft lines in the top left area',
            'right-top': 'parallel double weft lines in the top right area',
            'left-bottom': 'parallel double weft lines in the bottom left area',
            'right-bottom': 'parallel double weft lines in the bottom right area'
        },
        'thread and warp breakage': {
            'center-middle': 'combined thread and warp breakage defect in the center',
            'left-middle': 'combined thread and warp breakage defect on the left side',
            'right-middle': 'combined thread and warp breakage defect on the right side',
            'center-top': 'combined thread and warp breakage defect near the top',
            'center-bottom': 'combined thread and warp breakage defect near the bottom',
            'left-top': 'combined thread and warp breakage defect in the top left area',
            'right-top': 'combined thread and warp breakage defect in the top right area',
            'left-bottom': 'combined thread and warp breakage defect in the bottom left area',
            'right-bottom': 'combined thread and warp breakage defect in the bottom right area'
        }
    }
    
    if position_dict is None:
        return f"Unable to detect the precise location of the {defect_type}"
    
    position_key = f"{position_dict['x']}-{position_dict['y']}"
    
    defect_templates = templates.get(defect_type, templates['loose thread'])
    
    return defect_templates.get(position_key, f"{defect_type} defect in {position_dict['x']} {position_dict['y']} area") 