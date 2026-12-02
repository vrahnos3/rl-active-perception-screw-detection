"""Detection overlay used by the current environment."""
import cv2

def draw_boxes_on_image(image, boxes, model_names):
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get box coordinates
        class_id = int(box.cls)  # Get class id
        class_name = model_names[class_id]  # Get class name
        confidence = box.conf[0]  # Get confidence score

        if box.id is not None:
            track_id = int(box.id[0])
            label = f"{class_name}{track_id}: {confidence:.2f}"
        else:
            label = f"{class_name}: {confidence:.2f}"  # Prepare label text
        # Set color based on class id
        color = (0, 0, 255) if class_id == 0 else (255, 255, 0) if class_id == 1 else (0, 255, 0)
        # Draw label at different positions based on class
        if class_id == 0:
            cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=color, thickness=1)
        elif class_id == 1:
            cv2.putText(image, label, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=color, thickness=1)
        elif class_id == 2:
            cv2.putText(image, label, (x1 + 20, y2 - 5), cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=color, thickness=1)
        # Draw rectangle for bounding box
        cv2.rectangle(img=image, pt1=(x1, y1), pt2=(x2, y2), color=color, thickness=1)
    return image
